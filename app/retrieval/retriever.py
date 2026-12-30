"""Hybrid retrieval: BM25 + vector search -> Reciprocal Rank Fusion -> optional Cohere rerank."""

from __future__ import annotations

import time

from app.config import Settings
from app.docstore import DocStore
from app.embeddings import Embedder
from app.models import RetrievalResult, RetrievedChunk
from app.retrieval.bm25 import BM25Index
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.rerank import Reranker
from app.vectorstore import VectorStore

MODES = ("hybrid", "bm25", "vector")


class HybridRetriever:
    def __init__(self, *, docstore: DocStore, bm25: BM25Index, embedder: Embedder, vector_store: VectorStore,
                 reranker: Reranker | None, settings: Settings):
        self.docstore = docstore
        self.bm25 = bm25
        self.embedder = embedder
        self.vector_store = vector_store
        self.reranker = reranker
        self.settings = settings

    def retrieve(self, query: str, *, mode: str = "hybrid", rerank: bool = True,
                 top_k: int | None = None) -> RetrievalResult:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        query = query.strip()
        top_k = top_k or self.settings.final_top_k
        timings: dict[str, float] = {}
        use_rerank = bool(rerank and self.reranker is not None)
        result = RetrievalResult(query=query, mode=mode, reranked=use_rerank, timings_ms=timings)
        if not query:
            return result

        ranked_lists: dict[str, list[str]] = {}
        if mode in ("hybrid", "bm25"):
            t0 = time.perf_counter()
            ranked_lists["bm25"] = [cid for cid, _ in self.bm25.search(query, self.settings.bm25_top_k)]
            timings["bm25"] = (time.perf_counter() - t0) * 1000
        if mode in ("hybrid", "vector"):
            t0 = time.perf_counter()
            query_vector = self.embedder.embed_query(query)
            timings["embed_query"] = (time.perf_counter() - t0) * 1000
            t0 = time.perf_counter()
            ranked_lists["vector"] = [cid for cid, _ in self.vector_store.query(query_vector, self.settings.vector_top_k)]
            timings["vector_search"] = (time.perf_counter() - t0) * 1000

        fused = reciprocal_rank_fusion(ranked_lists, k=self.settings.rrf_k)
        # Load more than needed: vector hits for chunks deleted moments ago (Pinecone is eventually
        # consistent) have no docstore row and are skipped.
        chunks_by_id = self.docstore.get_chunks([h.id for h in fused[: self.settings.rerank_candidates * 2]])
        candidates = [h for h in fused if h.id in chunks_by_id][: self.settings.rerank_candidates]

        if use_rerank and candidates:
            t0 = time.perf_counter()
            order = self.reranker.rerank(query, [chunks_by_id[h.id] for h in candidates], top_k)
            timings["rerank"] = (time.perf_counter() - t0) * 1000
            picked = [(candidates[i], score) for i, score in order]
        else:
            picked = [(h, None) for h in candidates[:top_k]]

        for rank, (hit, rerank_score) in enumerate(picked, start=1):
            result.chunks.append(
                RetrievedChunk(
                    chunk=chunks_by_id[hit.id],
                    rank=rank,
                    rrf_score=hit.score,
                    bm25_rank=hit.ranks.get("bm25"),
                    vector_rank=hit.ranks.get("vector"),
                    rerank_score=rerank_score,
                )
            )
        return result
