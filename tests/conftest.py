from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from anthropic.types.beta import BetaMessage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.embeddings import HashingEmbedder  # noqa: E402
from app.llm import ClaudeLLM  # noqa: E402
from app.pipeline import KnowledgeAssistant  # noqa: E402

SAMPLE_DOCS = ROOT / "sample_docs"


def make_message(content: list[dict], stop_reason: str = "end_turn", **extra) -> BetaMessage:
    """Build a real SDK response object so parsing is tested against the actual types."""
    return BetaMessage.model_validate({
        "id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "stop_reason": stop_reason, "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 20},
        "content": content, **extra,
    })


def text_block(text: str, *doc_indexes: int, cited_text: str = "quoted text") -> dict:
    return {
        "type": "text", "text": text,
        "citations": [
            {"type": "char_location", "cited_text": cited_text, "document_index": i, "document_title": "t",
             "start_char_index": 0, "end_char_index": len(cited_text)}
            for i in doc_indexes
        ] or None,
    }


class FakeAnthropic:
    """Stands in for anthropic.Anthropic(); records every request."""

    def __init__(self, responder):
        self.calls: list[dict] = []

        def create(**kwargs):
            self.calls.append(kwargs)
            return responder(kwargs)

        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))


def default_responder(kwargs: dict) -> BetaMessage:
    if kwargs["system"].startswith("You turn a user's latest message"):
        return make_message([{"type": "text", "text": "How many PTO days do contractors get?"}])
    return make_message([
        {"type": "thinking", "thinking": "", "signature": "sig"},
        text_block("New employees get 20 days of PTO per year", 0, cited_text="20 days of paid time off"),
        text_block(", accrued monthly.", 0, 1, cited_text="accrued at 1.67 days per month"),
    ])


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", embedding_provider="hashing", vector_store="local", reranker="none")


@pytest.fixture
def fake_client() -> FakeAnthropic:
    return FakeAnthropic(default_responder)


@pytest.fixture
def assistant(settings: Settings, fake_client: FakeAnthropic):
    a = KnowledgeAssistant(settings, embedder=HashingEmbedder(), reranker=None, llm=ClaudeLLM(settings, client=fake_client))
    yield a
    a.close()


@pytest.fixture
def loaded_assistant(assistant: KnowledgeAssistant) -> KnowledgeAssistant:
    for f in sorted(SAMPLE_DOCS.iterdir()):
        assistant.ingest(f.name, f.read_bytes())
    return assistant
