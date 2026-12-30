"""Runtime settings, read once from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value if value else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # Storage
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data")

    # Claude
    anthropic_model: str = "claude-opus-5-5"
    answer_effort: str = "medium"  # low | medium | high | xhigh | max
    rewrite_effort: str = "low"
    use_refusal_fallbacks: bool = True
    answer_max_tokens: int = 16000

    # Embeddings: auto | cohere | pinecone | fastembed | hashing
    embedding_provider: str = "auto"
    cohere_embed_model: str = "embed-v4.0"
    pinecone_embed_model: str = "llama-text-embed-v2"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"

    # Vector store: auto | pinecone | local
    vector_store: str = "auto"
    pinecone_index: str = "enterprise-knowledge"
    pinecone_namespace: str = "default"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    # Reranker: auto | cohere | none
    reranker: str = "auto"
    cohere_rerank_model: str = "rerank-v3.5"

    # API keys (None = not configured)
    cohere_api_key: str | None = None
    pinecone_api_key: str | None = None

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Retrieval
    bm25_top_k: int = 20
    vector_top_k: int = 20
    rrf_k: int = 60
    rerank_candidates: int = 20
    final_top_k: int = 6

    # Conversation / uploads
    max_history_turns: int = 6
    max_upload_mb: int = 25

    @property
    def db_path(self) -> Path:
        return self.data_dir / "knowledge.db"

    def with_overrides(self, **kwargs) -> "Settings":
        return replace(self, **kwargs)


def load_settings(env_file: str | os.PathLike | None = None) -> Settings:
    """Build Settings from the environment. A .env file in the project root is loaded if present."""
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)
    data_dir = Path(_env("DATA_DIR", str(PROJECT_ROOT / "data")))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir

    settings = Settings(
        data_dir=data_dir,
        anthropic_model=_env("ANTHROPIC_MODEL", "claude-opus-5-5"),
        answer_effort=_env("ANSWER_EFFORT", "medium"),
        rewrite_effort=_env("REWRITE_EFFORT", "low"),
        use_refusal_fallbacks=_env_bool("USE_REFUSAL_FALLBACKS", True),
        answer_max_tokens=_env_int("ANSWER_MAX_TOKENS", 16000),
        embedding_provider=_env("EMBEDDING_PROVIDER", "auto").lower(),
        cohere_embed_model=_env("COHERE_EMBED_MODEL", "embed-v4.0"),
        pinecone_embed_model=_env("PINECONE_EMBED_MODEL", "llama-text-embed-v2"),
        fastembed_model=_env("FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5"),
        vector_store=_env("VECTOR_STORE", "auto").lower(),
        pinecone_index=_env("PINECONE_INDEX", "enterprise-knowledge"),
        pinecone_namespace=_env("PINECONE_NAMESPACE", "default"),
        pinecone_cloud=_env("PINECONE_CLOUD", "aws"),
        pinecone_region=_env("PINECONE_REGION", "us-east-1"),
        reranker=_env("RERANKER", "auto").lower(),
        cohere_rerank_model=_env("COHERE_RERANK_MODEL", "rerank-v3.5"),
        cohere_api_key=os.environ.get("COHERE_API_KEY", "").strip() or None,
        pinecone_api_key=os.environ.get("PINECONE_API_KEY", "").strip() or None,
        chunk_size=_env_int("CHUNK_SIZE", 1000),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 150),
        bm25_top_k=_env_int("BM25_TOP_K", 20),
        vector_top_k=_env_int("VECTOR_TOP_K", 20),
        rrf_k=_env_int("RRF_K", 60),
        rerank_candidates=_env_int("RERANK_CANDIDATES", 20),
        final_top_k=_env_int("FINAL_TOP_K", 6),
        max_history_turns=_env_int("MAX_HISTORY_TURNS", 6),
        max_upload_mb=_env_int("MAX_UPLOAD_MB", 25),
    )
    validate(settings)
    return settings


def validate(s: Settings) -> None:
    if s.embedding_provider not in {"auto", "cohere", "pinecone", "fastembed", "hashing"}:
        raise ValueError(f"EMBEDDING_PROVIDER must be auto|cohere|pinecone|fastembed|hashing, got {s.embedding_provider!r}")
    if s.vector_store not in {"auto", "pinecone", "local"}:
        raise ValueError(f"VECTOR_STORE must be auto|pinecone|local, got {s.vector_store!r}")
    if s.reranker not in {"auto", "cohere", "none"}:
        raise ValueError(f"RERANKER must be auto|cohere|none, got {s.reranker!r}")
    if s.chunk_overlap >= s.chunk_size:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
    if min(s.chunk_size, s.bm25_top_k, s.vector_top_k, s.rrf_k, s.rerank_candidates, s.final_top_k) <= 0:
        raise ValueError("Chunk size and retrieval sizes must be positive")
    if s.chunk_overlap < 0 or s.max_history_turns < 0 or s.max_upload_mb <= 0:
        raise ValueError("CHUNK_OVERLAP / MAX_HISTORY_TURNS must be >= 0 and MAX_UPLOAD_MB > 0")
    for name in ("answer_effort", "rewrite_effort"):
        if getattr(s, name) not in {"low", "medium", "high", "xhigh", "max"}:
            raise ValueError(f"{name.upper()} must be low|medium|high|xhigh|max")
