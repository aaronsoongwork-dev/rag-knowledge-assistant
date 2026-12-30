"""Embedding providers.

* cohere    - Cohere embed-v4.0 (needs COHERE_API_KEY; the same key powers reranking)
* pinecone  - Pinecone Inference, e.g. llama-text-embed-v2 (needs PINECONE_API_KEY)
* fastembed - local ONNX model, e.g. BAAI/bge-small-en-v1.5 (`pip install fastembed`)
* hashing   - offline feature-hashing baseline, no downloads; used by the tests

Documents and queries are embedded differently ("search_document" vs "search_query", or
"passage" vs "query") because asymmetric retrieval models are trained that way.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Protocol, Sequence

from app.config import Settings
from app.models import ProviderError
from app.text_utils import tokenize


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _batched(items: Sequence[str], size: int):
    for start in range(0, len(items), size):
        yield list(items[start:start + size])


class HashingEmbedder:
    """Sparse lexical features (unigrams + bigrams) hashed into a dense, L2-normalised vector.

    It has no notion of synonyms, so it is a baseline, not a semantic model. Its value is that it is
    deterministic and offline, which makes the whole pipeline testable without any API key.
    """

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.name = f"hashing:{dim}"

    def _vector(self, text: str) -> list[float]:
        tokens = tokenize(text)
        features = Counter(tokens)
        features.update(f"{a}_{b}" for a, b in zip(tokens, tokens[1:]))
        vec = [0.0] * self.dim
        for feature, count in features.items():
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vec[bucket] += sign * (1.0 + math.log(count))
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


class CohereEmbedder:
    BATCH = 96  # Cohere's per-request text limit

    def __init__(self, api_key: str, model: str, client=None):
        if client is None:
            import cohere

            client = cohere.ClientV2(api_key=api_key)
        self._client = client
        self.model = model
        self.name = f"cohere:{model}"

    def _embed(self, texts: Sequence[str], input_type: str) -> list[list[float]]:
        out: list[list[float]] = []
        for batch in _batched(texts, self.BATCH):
            try:
                response = self._client.embed(
                    model=self.model, input_type=input_type, texts=batch, embedding_types=["float"]
                )
            except Exception as exc:
                raise ProviderError(f"Cohere embedding failed: {exc}") from exc
            vectors = response.embeddings.float_
            if not vectors or len(vectors) != len(batch):
                raise ProviderError("Cohere returned an unexpected number of embeddings")
            out.extend([list(map(float, v)) for v in vectors])
        return out

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "search_document")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "search_query")[0]


class PineconeEmbedder:
    BATCH = 96  # llama-text-embed-v2 accepts at most 96 inputs per request

    def __init__(self, api_key: str, model: str, client=None):
        if client is None:
            from pinecone import Pinecone

            client = Pinecone(api_key=api_key)
        self._pc = client
        self.model = model
        self.name = f"pinecone:{model}"

    def _embed(self, texts: Sequence[str], input_type: str) -> list[list[float]]:
        out: list[list[float]] = []
        for batch in _batched(texts, self.BATCH):
            try:
                result = self._pc.inference.embed(
                    model=self.model, inputs=batch, parameters={"input_type": input_type, "truncate": "END"}
                )
            except Exception as exc:
                raise ProviderError(f"Pinecone embedding failed: {exc}") from exc
            items = list(getattr(result, "data", result))
            if len(items) != len(batch):
                raise ProviderError("Pinecone returned an unexpected number of embeddings")
            out.extend([list(map(float, item["values"] if isinstance(item, dict) else item.values)) for item in items])
        return out

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts, "passage")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "query")[0]


class FastEmbedEmbedder:
    def __init__(self, model: str):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(model_name=model)
        self.name = f"fastembed:{model}"

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [v.tolist() for v in self._model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


def _fastembed_installed() -> bool:
    try:
        import fastembed  # noqa: F401
    except ImportError:
        return False
    return True


def resolve_embedding_provider(settings: Settings) -> str:
    provider = settings.embedding_provider
    if provider != "auto":
        return provider
    if settings.cohere_api_key:
        return "cohere"
    if settings.pinecone_api_key:
        return "pinecone"
    if _fastembed_installed():
        return "fastembed"
    return "hashing"


def build_embedder(settings: Settings) -> Embedder:
    provider = resolve_embedding_provider(settings)
    if provider == "cohere":
        if not settings.cohere_api_key:
            raise ValueError("EMBEDDING_PROVIDER=cohere requires COHERE_API_KEY")
        return CohereEmbedder(settings.cohere_api_key, settings.cohere_embed_model)
    if provider == "pinecone":
        if not settings.pinecone_api_key:
            raise ValueError("EMBEDDING_PROVIDER=pinecone requires PINECONE_API_KEY")
        return PineconeEmbedder(settings.pinecone_api_key, settings.pinecone_embed_model)
    if provider == "fastembed":
        if not _fastembed_installed():
            raise ValueError("EMBEDDING_PROVIDER=fastembed requires `pip install fastembed`")
        return FastEmbedEmbedder(settings.fastembed_model)
    return HashingEmbedder()
