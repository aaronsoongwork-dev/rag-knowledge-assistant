"""KnowledgeAssistant: the one object the API and CLI talk to.

ingest:  file -> sections -> chunks -> embeddings -> vector store + docstore -> BM25 rebuild
ask:     question (+ history) -> standalone query -> hybrid retrieval -> Claude answer with citations
"""

from __future__ import annotations

import hashlib
import threading
import time
import uuid
from dataclasses import dataclass

from app.config import Settings
from app.conversation import ConversationStore, Turn
from app.docstore import DocStore
from app.embeddings import Embedder, build_embedder
from app.ingestion import chunk_sections, load_document
from app.ingestion.loaders import file_extension
from app.llm import ClaudeLLM
from app.models import (
    Document,
    DocumentTooLargeError,
    IndexMismatchError,
    RetrievalResult,
    UnsupportedDocumentError,
)
from app.retrieval import BM25Index, HybridRetriever
from app.retrieval.rerank import Reranker, build_reranker
from app.vectorstore import VectorStore, build_vector_store

SIGNATURE_KEY = "index_signature"
EMBED_BATCH = 96


@dataclass
class IngestResult:
    document: Document
    duplicate: bool

    def to_dict(self) -> dict:
        return {"document": self.document.to_dict(), "duplicate": self.duplicate}


class KnowledgeAssistant:
    def __init__(self, settings: Settings, *, embedder: Embedder | None = None,
                 vector_store: VectorStore | None = None, reranker: Reranker | None | str = "auto",
                 llm: ClaudeLLM | None = None):
        self.settings = settings
        self.docstore = DocStore(settings.db_path)
        self.embedder = embedder or build_embedder(settings)
        self.vector_store = vector_store or build_vector_store(settings, self.docstore)
        self.reranker = build_reranker(settings) if reranker == "auto" else reranker
        self.llm = llm or ClaudeLLM(settings)
        self.conversations = ConversationStore(max_turns=settings.max_history_turns)
        self.bm25 = BM25Index()
        self.retriever = HybridRetriever(
            docstore=self.docstore, bm25=self.bm25, embedder=self.embedder, vector_store=self.vector_store,
            reranker=self.reranker, settings=settings,
        )
        self._write_lock = threading.Lock()
        self._rebuild_bm25()

    # ---- index bookkeeping -----------------------------------------------------------------
    @property
    def index_signature(self) -> str:
        """Identifies which embedding model + vector store the stored vectors came from."""
        return f"{self.embedder.name}|{self.vector_store.name}"

    def index_is_stale(self) -> bool:
        stored = self.docstore.get_meta(SIGNATURE_KEY)
        return self.docstore.count_chunks() > 0 and stored is not None and stored != self.index_signature

    def _check_index(self) -> None:
        if self.index_is_stale():
            raise IndexMismatchError(
                f"The index was built with '{self.docstore.get_meta(SIGNATURE_KEY)}' but the app is now configured "
                f"for '{self.index_signature}'. Re-embed everything with `python -m app.cli reindex` "
                "(or POST /api/reindex)."
            )

    def _rebuild_bm25(self) -> None:
        self.bm25.build((c.id, c.search_text) for c in self.docstore.all_chunks())

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), EMBED_BATCH):
            vectors.extend(self.embedder.embed_documents(texts[start:start + EMBED_BATCH]))
        return vectors

    # ---- documents -------------------------------------------------------------------------
    def ingest(self, filename: str, data: bytes) -> IngestResult:
        filename = filename.replace("\\", "/").rsplit("/", 1)[-1].strip() or "document"
        if len(data) > self.settings.max_upload_mb * 1024 * 1024:
            raise DocumentTooLargeError(f"'{filename}' is larger than {self.settings.max_upload_mb} MB.")
        sha256 = hashlib.sha256(data).hexdigest()

        with self._write_lock:
            self._check_index()
            existing = self.docstore.get_document_by_hash(sha256)
            if existing:
                return IngestResult(existing, duplicate=True)

            sections = load_document(filename, data)
            doc_id = uuid.uuid4().hex[:12]
            chunks = chunk_sections(sections, doc_id=doc_id, filename=filename,
                                    chunk_size=self.settings.chunk_size, chunk_overlap=self.settings.chunk_overlap)
            if not chunks:
                raise UnsupportedDocumentError(f"No text could be extracted from '{filename}'.")

            # Embed first: if the provider fails, nothing has been written yet.
            vectors = self._embed_texts([c.search_text for c in chunks])
            document = self.docstore.add_document(doc_id=doc_id, filename=filename,
                                                  file_type=file_extension(filename).lstrip("."),
                                                  sha256=sha256, size_bytes=len(data), chunks=chunks)
            try:
                self.vector_store.upsert(chunks, vectors)
            except Exception:
                self.docstore.delete_document(doc_id)
                raise
            self.docstore.set_meta(SIGNATURE_KEY, self.index_signature)
            self._rebuild_bm25()
            return IngestResult(document, duplicate=False)

    def list_documents(self) -> list[Document]:
        return self.docstore.list_documents()

    def delete_document(self, doc_id: str) -> bool:
        with self._write_lock:
            if self.docstore.get_document(doc_id) is None:
                return False
            chunk_ids = self.docstore.delete_document(doc_id)
            self.vector_store.delete(chunk_ids)
            self._rebuild_bm25()
            return True

    def reindex(self) -> dict:
        """Re-embed every chunk with the currently configured embedder / vector store."""
        with self._write_lock:
            t0 = time.perf_counter()
            chunks = self.docstore.all_chunks()
            vectors = self._embed_texts([c.search_text for c in chunks])
            self.vector_store.clear()
            for start in range(0, len(chunks), 500):
                self.vector_store.upsert(chunks[start:start + 500], vectors[start:start + 500])
            self.docstore.set_meta(SIGNATURE_KEY, self.index_signature)
            self._rebuild_bm25()
            return {"chunks": len(chunks), "signature": self.index_signature,
                    "seconds": round(time.perf_counter() - t0, 2)}

    # ---- retrieval and answering -----------------------------------------------------------
    def search(self, query: str, *, mode: str = "hybrid", rerank: bool = True, top_k: int | None = None) -> RetrievalResult:
        self._check_index()
        return self.retriever.retrieve(query, mode=mode, rerank=rerank, top_k=top_k)

    def ask(self, question: str, session_id: str | None = None) -> dict:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")
        self._check_index()
        session_id = session_id or self.conversations.new_session_id()
        history = self.conversations.history(session_id)

        t0 = time.perf_counter()
        standalone = self.llm.rewrite_query(history, question) if history else question
        rewrite_ms = (time.perf_counter() - t0) * 1000

        retrieval = self.retriever.retrieve(standalone)
        retrieval.timings_ms["rewrite"] = rewrite_ms

        t0 = time.perf_counter()
        answer = self.llm.answer(question, history, [rc.chunk for rc in retrieval.chunks])
        retrieval.timings_ms["generate"] = (time.perf_counter() - t0) * 1000

        if answer.stop_reason != "refusal":
            self.conversations.append(session_id, Turn(question=question, answer=answer.plain_text))
        return {
            "session_id": session_id,
            "question": question,
            "standalone_query": standalone,
            "answer": answer.to_dict(),
            "retrieval": retrieval.to_dict(),
        }

    def reset_conversation(self, session_id: str) -> None:
        self.conversations.reset(session_id)

    def status(self) -> dict:
        stored = self.docstore.get_meta(SIGNATURE_KEY)
        return {
            "documents": len(self.docstore.list_documents()),
            "chunks": self.docstore.count_chunks(),
            "embedder": self.embedder.name,
            "vector_store": self.vector_store.name,
            "reranker": self.reranker.name if self.reranker else None,
            "llm_model": self.settings.anthropic_model,
            "index_signature": stored,
            "index_stale": self.index_is_stale(),
            "retrieval": {
                "bm25_top_k": self.settings.bm25_top_k, "vector_top_k": self.settings.vector_top_k,
                "rrf_k": self.settings.rrf_k, "rerank_candidates": self.settings.rerank_candidates,
                "final_top_k": self.settings.final_top_k,
            },
        }

    def close(self) -> None:
        self.docstore.close()
