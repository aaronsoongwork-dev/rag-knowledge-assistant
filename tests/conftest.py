from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import types

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.embeddings import HashingEmbedder  # noqa: E402
from app.llm import GeminiLLM  # noqa: E402
from app.pipeline import KnowledgeAssistant  # noqa: E402

SAMPLE_DOCS = ROOT / "sample_docs"


def make_response(text: str, finish_reason: str = "STOP", *, thought: str | None = None,
                  block_reason: str | None = None) -> types.GenerateContentResponse:
    """Build a real google-genai response object so parsing is tested against the actual types."""
    parts = ([{"text": thought, "thought": True}] if thought else []) + ([{"text": text}] if text else [])
    data: dict = {
        "model_version": "gemini-test",
        "usage_metadata": {"prompt_token_count": 100, "candidates_token_count": 20},
        "candidates": [] if block_reason else [
            {"content": {"role": "model", "parts": parts}, "finish_reason": finish_reason}
        ],
    }
    if block_reason:
        data["prompt_feedback"] = {"block_reason": block_reason}
    return types.GenerateContentResponse.model_validate(data)


class FakeGenAI:
    """Stands in for genai.Client(); records every generate_content call."""

    def __init__(self, responder):
        self.calls: list[dict] = []

        def generate_content(**kwargs):
            self.calls.append(kwargs)
            return responder(kwargs)

        self.models = SimpleNamespace(generate_content=generate_content)


def default_responder(kwargs: dict) -> types.GenerateContentResponse:
    if kwargs["config"].system_instruction.startswith("You turn a user's latest message"):
        return make_response("How many PTO days do contractors get?")
    return make_response("New employees get 20 days of PTO per year [1], accrued monthly. [1][2]",
                         thought="thinking about it")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", embedding_provider="hashing", vector_store="local", reranker="none")


@pytest.fixture
def fake_client() -> FakeGenAI:
    return FakeGenAI(default_responder)


@pytest.fixture
def assistant(settings: Settings, fake_client: FakeGenAI):
    a = KnowledgeAssistant(settings, embedder=HashingEmbedder(), reranker=None, llm=GeminiLLM(settings, client=fake_client))
    yield a
    a.close()


@pytest.fixture
def loaded_assistant(assistant: KnowledgeAssistant) -> KnowledgeAssistant:
    for f in sorted(SAMPLE_DOCS.iterdir()):
        assistant.ingest(f.name, f.read_bytes())
    return assistant
