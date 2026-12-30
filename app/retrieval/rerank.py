"""Second-stage reranking with Cohere Rerank (a cross-encoder).

First-stage retrievers (BM25, vectors) score the query and each chunk independently. A cross-encoder
reads the query and chunk together, which is far more accurate but too slow to run on the whole
corpus, so it only re-orders the ~20 fused candidates.
"""

from __future__ import annotations

from typing import Protocol, Sequence

from app.config import Settings
from app.models import Chunk, ProviderError


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, chunks: Sequence[Chunk], top_n: int) -> list[tuple[int, float]]:
        """Return (index into `chunks`, relevance score) pairs, best first."""
        ...


class CohereReranker:
    def __init__(self, api_key: str, model: str, client=None):
        if client is None:
            import cohere

            client = cohere.ClientV2(api_key=api_key)
        self._client = client
        self.model = model
        self.name = f"cohere:{model}"

    def rerank(self, query: str, chunks: Sequence[Chunk], top_n: int) -> list[tuple[int, float]]:
        if not chunks or top_n <= 0:
            return []
        try:
            response = self._client.rerank(
                model=self.model,
                query=query,
                documents=[c.search_text for c in chunks],
                top_n=min(top_n, len(chunks)),
            )
        except Exception as exc:
            raise ProviderError(f"Cohere rerank failed: {exc}") from exc
        results = [(int(r.index), float(r.relevance_score)) for r in response.results]
        if any(not 0 <= i < len(chunks) for i, _ in results):
            raise ProviderError("Cohere rerank returned an out-of-range index")
        return sorted(results, key=lambda item: -item[1])


def resolve_reranker(settings: Settings) -> str:
    if settings.reranker != "auto":
        return settings.reranker
    return "cohere" if settings.cohere_api_key else "none"


def build_reranker(settings: Settings) -> Reranker | None:
    kind = resolve_reranker(settings)
    if kind == "cohere":
        if not settings.cohere_api_key:
            raise ValueError("RERANKER=cohere requires COHERE_API_KEY")
        return CohereReranker(settings.cohere_api_key, settings.cohere_rerank_model)
    return None
