"""Core data types shared across the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


class RAGError(Exception):
    """Base class for errors that should be shown to the user as-is."""


class UnsupportedDocumentError(RAGError):
    pass


class DocumentTooLargeError(RAGError):
    pass


class IndexMismatchError(RAGError):
    pass


class LLMUnavailableError(RAGError):
    pass


class ProviderError(RAGError):
    """An external provider (Pinecone, Cohere, Gemini) failed."""


@dataclass(frozen=True)
class Section:
    """A piece of a source document before chunking: one PDF page, or one heading's body."""

    text: str
    page: int | None = None
    heading: str | None = None


@dataclass(frozen=True)
class Document:
    id: str
    filename: str
    file_type: str
    sha256: str
    size_bytes: int
    num_chunks: int
    created_at: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    filename: str
    chunk_index: int
    text: str
    page: int | None = None
    heading: str | None = None

    @property
    def location(self) -> str:
        parts = []
        if self.page is not None:
            parts.append(f"p. {self.page}")
        if self.heading:
            parts.append(self.heading)
        return " · ".join(parts) if parts else f"chunk {self.chunk_index + 1}"

    @property
    def search_text(self) -> str:
        """Text used for embedding / BM25 / reranking: a contextual header plus the chunk body.

        Prefixing the file name and heading ("contextual chunk headers") helps retrieval when the
        body alone does not mention what it is about.
        """
        header = self.filename
        if self.heading:
            header += f" > {self.heading}"
        return f"{header}\n{self.text}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["location"] = self.location
        return d


@dataclass
class RetrievedChunk:
    chunk: Chunk
    rank: int
    rrf_score: float | None = None
    bm25_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None

    def to_dict(self) -> dict:
        return {
            "rank": self.rank,
            "chunk": self.chunk.to_dict(),
            "rrf_score": self.rrf_score,
            "bm25_rank": self.bm25_rank,
            "vector_rank": self.vector_rank,
            "rerank_score": self.rerank_score,
        }


@dataclass
class RetrievalResult:
    query: str
    mode: str
    reranked: bool
    chunks: list[RetrievedChunk] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "mode": self.mode,
            "reranked": self.reranked,
            "chunks": [c.to_dict() for c in self.chunks],
            "timings_ms": {k: round(v, 1) for k, v in self.timings_ms.items()},
        }
