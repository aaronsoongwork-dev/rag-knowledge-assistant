"""Vector stores: Pinecone (serverless) or a local exact-search store backed by SQLite + NumPy."""

from __future__ import annotations

import threading
from typing import Protocol, Sequence

import numpy as np

from app.config import Settings
from app.docstore import DocStore
from app.models import Chunk, ProviderError


class VectorStore(Protocol):
    name: str

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None: ...

    def query(self, vector: Sequence[float], top_k: int) -> list[tuple[str, float]]: ...

    def delete(self, ids: Sequence[str]) -> None: ...

    def clear(self) -> None: ...


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class LocalVectorStore:
    """Exact cosine-similarity search. Fine for tens of thousands of chunks; Pinecone beyond that."""

    name = "local"

    def __init__(self, docstore: DocStore):
        self._docstore = docstore
        self._lock = threading.RLock()
        self._ids: list[str] = []
        self._matrix = np.zeros((0, 0), dtype=np.float32)
        rows = docstore.load_vectors()
        if rows:
            self._ids = [cid for cid, _ in rows]
            self._matrix = np.vstack([np.frombuffer(blob, dtype=np.float32) for _, blob in rows])

    @property
    def dimension(self) -> int | None:
        return self._matrix.shape[1] if self._ids else None

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return
        new = _normalize(np.asarray(vectors, dtype=np.float32))
        with self._lock:
            if self._ids and new.shape[1] != self._matrix.shape[1]:
                raise ProviderError(
                    f"Embedding dimension {new.shape[1]} does not match the index ({self._matrix.shape[1]}). Reindex."
                )
            self._docstore.save_vectors([(c.id, row.tobytes()) for c, row in zip(chunks, new)])
            replace = {c.id for c in chunks}
            keep = [i for i, cid in enumerate(self._ids) if cid not in replace]
            old = self._matrix[keep] if keep else np.zeros((0, new.shape[1]), dtype=np.float32)
            self._ids = [self._ids[i] for i in keep] + [c.id for c in chunks]
            self._matrix = np.vstack([old, new]) if len(old) else new

    def query(self, vector: Sequence[float], top_k: int) -> list[tuple[str, float]]:
        with self._lock:
            if not self._ids or top_k <= 0:
                return []
            q = np.asarray(vector, dtype=np.float32)
            if q.shape[0] != self._matrix.shape[1]:
                raise ProviderError("Query embedding dimension does not match the index. Reindex.")
            norm = np.linalg.norm(q)
            if norm == 0:
                return []
            scores = self._matrix @ (q / norm)
            k = min(top_k, len(self._ids))
            top = np.argpartition(-scores, k - 1)[:k]
            top = top[np.argsort(-scores[top], kind="stable")]
            return [(self._ids[i], float(scores[i])) for i in top]

    def delete(self, ids: Sequence[str]) -> None:
        remove = set(ids)
        with self._lock:
            self._docstore.delete_vectors(list(remove))
            keep = [i for i, cid in enumerate(self._ids) if cid not in remove]
            self._ids = [self._ids[i] for i in keep]
            self._matrix = self._matrix[keep] if keep else np.zeros((0, 0), dtype=np.float32)

    def clear(self) -> None:
        with self._lock:
            self._docstore.clear_vectors()
            self._ids = []
            self._matrix = np.zeros((0, 0), dtype=np.float32)


class PineconeVectorStore:
    """Pinecone serverless index. The index is created on first upsert, sized to the embeddings."""

    UPSERT_BATCH = 100
    DELETE_BATCH = 1000

    def __init__(self, *, api_key: str, index_name: str, namespace: str, cloud: str, region: str, client=None):
        if client is None:
            from pinecone import Pinecone

            client = Pinecone(api_key=api_key)
        self._pc = client
        self._index_name = index_name
        self._namespace = namespace
        self._cloud = cloud
        self._region = region
        self._index = None
        self._lock = threading.Lock()
        self.name = f"pinecone:{index_name}/{namespace}"

    def _get_index(self, dimension: int | None):
        """Return the index handle; create the index if needed (only when a dimension is known)."""
        with self._lock:
            if self._index is not None:
                return self._index
            try:
                exists = self._pc.has_index(self._index_name)
                if not exists:
                    if dimension is None:
                        return None
                    from pinecone import ServerlessSpec

                    self._pc.create_index(
                        name=self._index_name,
                        dimension=dimension,
                        metric="cosine",
                        spec=ServerlessSpec(cloud=self._cloud, region=self._region),
                        timeout=180,  # block until the index is ready (seconds)
                    )
                else:
                    existing_dim = getattr(self._pc.describe_index(self._index_name), "dimension", None)
                    if dimension is not None and existing_dim is not None and existing_dim != dimension:
                        raise ProviderError(
                            f"Pinecone index '{self._index_name}' has dimension {existing_dim}, but the embedding "
                            f"model produces {dimension}. Use another PINECONE_INDEX or the matching model."
                        )
                self._index = self._pc.Index(self._index_name)
                return self._index
            except ProviderError:
                raise
            except Exception as exc:
                raise ProviderError(f"Pinecone index setup failed: {exc}") from exc

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return
        index = self._get_index(len(vectors[0]))
        records = []
        for chunk, vector in zip(chunks, vectors):
            metadata = {"doc_id": chunk.doc_id, "filename": chunk.filename, "chunk_index": chunk.chunk_index,
                        "text": chunk.text}
            if chunk.page is not None:
                metadata["page"] = chunk.page
            if chunk.heading:
                metadata["heading"] = chunk.heading
            records.append({"id": chunk.id, "values": [float(v) for v in vector], "metadata": metadata})
        try:
            for start in range(0, len(records), self.UPSERT_BATCH):
                index.upsert(vectors=records[start:start + self.UPSERT_BATCH], namespace=self._namespace)
        except Exception as exc:
            raise ProviderError(f"Pinecone upsert failed: {exc}") from exc

    def query(self, vector: Sequence[float], top_k: int) -> list[tuple[str, float]]:
        index = self._get_index(None)
        if index is None or top_k <= 0:
            return []
        try:
            response = index.query(vector=[float(v) for v in vector], top_k=top_k, namespace=self._namespace,
                                   include_metadata=False)
        except Exception as exc:
            raise ProviderError(f"Pinecone query failed: {exc}") from exc
        return [(m.id, float(m.score)) for m in response.matches]

    def delete(self, ids: Sequence[str]) -> None:
        ids = list(ids)
        if not ids:
            return
        index = self._get_index(None)
        if index is None:
            return
        try:
            for start in range(0, len(ids), self.DELETE_BATCH):
                index.delete(ids=ids[start:start + self.DELETE_BATCH], namespace=self._namespace)
        except Exception as exc:
            raise ProviderError(f"Pinecone delete failed: {exc}") from exc

    def clear(self) -> None:
        index = self._get_index(None)
        if index is None:
            return
        from pinecone.errors import NotFoundError

        try:
            index.delete(delete_all=True, namespace=self._namespace)
        except NotFoundError:
            return  # the namespace does not exist yet: nothing to clear
        except Exception as exc:
            raise ProviderError(f"Pinecone clear failed: {exc}") from exc


def resolve_vector_store(settings: Settings) -> str:
    if settings.vector_store != "auto":
        return settings.vector_store
    return "pinecone" if settings.pinecone_api_key else "local"


def build_vector_store(settings: Settings, docstore: DocStore) -> VectorStore:
    kind = resolve_vector_store(settings)
    if kind == "pinecone":
        if not settings.pinecone_api_key:
            raise ValueError("VECTOR_STORE=pinecone requires PINECONE_API_KEY")
        return PineconeVectorStore(
            api_key=settings.pinecone_api_key, index_name=settings.pinecone_index,
            namespace=settings.pinecone_namespace, cloud=settings.pinecone_cloud, region=settings.pinecone_region,
        )
    return LocalVectorStore(docstore)
