import pytest
from google.genai import errors

from app.embeddings import HashingEmbedder
from app.evaluation import evaluate, load_dataset
from app.llm import NO_CONTEXT_ANSWER, GeminiLLM, parse_answer, parse_citations
from app.models import (
    Chunk,
    DocumentTooLargeError,
    IndexMismatchError,
    LLMUnavailableError,
    ProviderError,
    UnsupportedDocumentError,
)
from app.pipeline import KnowledgeAssistant
from tests.conftest import ROOT, FakeGenAI, make_response


def _chunks(n: int) -> list[Chunk]:
    return [Chunk(id=f"c{i}", doc_id="d", filename=f"f{i}.txt", chunk_index=i, text=f"text {i}") for i in range(n)]


def test_ingest_dedup_and_status(loaded_assistant):
    status = loaded_assistant.status()
    assert status["documents"] == 4 and status["chunks"] > 10
    assert status["index_stale"] is False
    assert status["llm_model"] == "gemini-flash-latest"
    again = loaded_assistant.ingest("copy.md", (ROOT / "sample_docs" / "employee_handbook.md").read_bytes())
    assert again.duplicate and again.document.filename == "employee_handbook.md"
    assert loaded_assistant.status()["documents"] == 4


def test_ingest_rejects_bad_files(assistant):
    with pytest.raises(UnsupportedDocumentError):
        assistant.ingest("x.exe", b"MZ")
    big = b"a" * (assistant.settings.max_upload_mb * 1024 * 1024 + 1)
    with pytest.raises(DocumentTooLargeError):
        assistant.ingest("big.txt", big)
    assert assistant.status()["documents"] == 0


def test_ingest_rolls_back_when_vector_store_fails(assistant, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("vector store down")

    monkeypatch.setattr(assistant.vector_store, "upsert", boom)
    with pytest.raises(RuntimeError):
        assistant.ingest("a.txt", b"Some policy text about laptops.")
    assert assistant.status()["documents"] == 0 and assistant.status()["chunks"] == 0


def test_hybrid_search_finds_expected_passages(loaded_assistant):
    result = loaded_assistant.search("What is the Atlas API rate limit on the Enterprise plan?")
    top = result.chunks[0]
    assert top.chunk.filename == "atlas_product_spec.pdf" and top.chunk.page == 2
    assert top.rrf_score > 0 and (top.bm25_rank or top.vector_rank)
    assert [rc.rank for rc in result.chunks] == list(range(1, len(result.chunks) + 1))
    assert len(result.chunks) == loaded_assistant.settings.final_top_k
    for mode in ("bm25", "vector"):
        assert loaded_assistant.search("minimum password length", mode=mode).chunks[0].chunk.filename == "it_security_policy.txt"


def test_retrieval_eval_meets_baseline(loaded_assistant):
    items = load_dataset(ROOT / "eval" / "dataset.json")
    chunks = loaded_assistant.docstore.all_chunks()
    for item in items:  # every labelled answer must exist in the corpus, otherwise the eval is broken
        assert any(item.is_relevant(c) for c in chunks), item.question
    report = evaluate("hybrid", items, lambda q: [rc.chunk for rc in loaded_assistant.search(q, top_k=5).chunks], 5)
    assert report.recall_at_k >= 0.9 and report.mrr >= 0.8


def test_delete_removes_from_every_index(loaded_assistant):
    doc = next(d for d in loaded_assistant.list_documents() if d.filename == "atlas_product_spec.pdf")
    assert loaded_assistant.delete_document(doc.id) is True
    for mode in ("bm25", "vector", "hybrid"):
        hits = loaded_assistant.search("Atlas API rate limit 5,000 requests", mode=mode).chunks
        assert all(rc.chunk.filename != "atlas_product_spec.pdf" for rc in hits)
    assert loaded_assistant.delete_document(doc.id) is False


def test_index_signature_mismatch_requires_reindex(loaded_assistant, settings, fake_client):
    loaded_assistant.close()
    other = KnowledgeAssistant(settings, embedder=HashingEmbedder(dim=256), reranker=None,
                               llm=GeminiLLM(settings, client=fake_client))
    try:
        assert other.status()["index_stale"] is True
        with pytest.raises(IndexMismatchError):
            other.search("vacation days")
        with pytest.raises(IndexMismatchError):
            other.ingest("n.txt", b"new text")
        info = other.reindex()
        assert info["chunks"] == other.status()["chunks"] and other.status()["index_stale"] is False
        assert other.search("vacation days").chunks
    finally:
        other.close()


def test_ask_sends_numbered_sources_and_maps_citations(loaded_assistant, fake_client):
    result = loaded_assistant.ask("How many vacation days do new employees get?")
    call = fake_client.calls[-1]
    assert call["model"] == "gemini-flash-latest"
    assert call["config"].system_instruction.startswith("You are the company's internal knowledge assistant")
    assert call["config"].max_output_tokens == 16000
    prompt = call["contents"]
    retrieved = result["retrieval"]["chunks"]
    for number, rc in enumerate(retrieved, start=1):
        assert f'<source id="{number}" title="{rc["chunk"]["filename"]} ({rc["chunk"]["location"]})">' in prompt
        assert rc["chunk"]["text"] in prompt
    assert prompt.endswith("Question: How many vacation days do new employees get?")

    answer = result["answer"]
    # the thought part is skipped; the space before each marker is removed
    assert answer["text"] == "New employees get 20 days of PTO per year[1], accrued monthly.[1][2]"
    assert [s["number"] for s in answer["sources"]] == [1, 2]
    assert answer["sources"][0]["chunk_id"] == retrieved[0]["chunk"]["id"]
    assert answer["sources"][1]["chunk_id"] == retrieved[1]["chunk"]["id"]
    assert answer["usage"] == {"input_tokens": 100, "output_tokens": 20}
    assert answer["model"] == "gemini-test" and answer["stop_reason"] == "end_turn"
    assert result["standalone_query"] == result["question"]  # first turn: no rewrite call
    assert len(fake_client.calls) == 1


def test_follow_up_rewrites_query_with_history(loaded_assistant, fake_client):
    first = loaded_assistant.ask("How many vacation days do new employees get?")
    second = loaded_assistant.ask("What about contractors?", first["session_id"])
    rewrite_call, answer_call = fake_client.calls[-2], fake_client.calls[-1]
    assert rewrite_call["config"].system_instruction.startswith("You turn a user's latest message")
    assert "How many vacation days" in rewrite_call["contents"]
    assert second["standalone_query"] == "How many PTO days do contractors get?"
    assert second["retrieval"]["query"] == "How many PTO days do contractors get?"
    prompt = answer_call["contents"]
    assert "<conversation_history>" in prompt and "Assistant: New employees get 20 days" in prompt
    history = prompt.split("<conversation_history>")[1]
    assert "[1]" not in history  # history stores the answer without citation markers
    loaded_assistant.reset_conversation(first["session_id"])
    assert loaded_assistant.conversations.history(first["session_id"]) == []


def test_history_is_capped(loaded_assistant):
    session = "s1"
    for i in range(loaded_assistant.settings.max_history_turns + 3):
        loaded_assistant.ask(f"Question {i} about vacation days?", session)
    assert len(loaded_assistant.conversations.history(session)) == loaded_assistant.settings.max_history_turns


def test_no_retrieved_chunks_skips_the_llm(assistant, fake_client):
    result = assistant.ask("Anything?")
    assert result["answer"]["text"] == NO_CONTEXT_ANSWER and fake_client.calls == []


def test_parse_citations_validates_and_renumbers():
    chunks = _chunks(3)
    segments, sources = parse_citations("Alpha [3]. Beta [1, 3] [2]. Founded [2026]. Gamma [9].", chunks)
    assert [s.chunk.id for s in sources] == ["c2", "c0", "c1"]  # numbered by first use
    assert segments == [
        {"text": "Alpha", "citations": [1]},
        {"text": ". Beta", "citations": [2, 1, 3]},
        {"text": ". Founded [2026]. Gamma [9].", "citations": []},  # not real source ids: left as text
    ]
    assert parse_citations("No citations here.", chunks) == ([{"text": "No citations here.", "citations": []}], [])
    assert parse_citations("[1] leads.", chunks)[0] == [{"text": "", "citations": [1]}, {"text": " leads.", "citations": []}]


def test_parse_answer_handles_refusal_block_and_max_tokens():
    chunks = _chunks(1)
    safety = parse_answer(make_response("", "SAFETY"), chunks)
    assert safety.stop_reason == "refusal" and safety.text == "I can't help with that request." and "SAFETY" in safety.notice

    blocked = parse_answer(make_response("", block_reason="PROHIBITED_CONTENT"), chunks)
    assert blocked.stop_reason == "refusal" and "PROHIBITED_CONTENT" in blocked.notice

    cut = parse_answer(make_response("Partial [1] and [7]", "MAX_TOKENS"), chunks)
    assert cut.text == "Partial[1] and [7]" and cut.stop_reason == "max_tokens" and "cut off" in cut.notice


def test_refused_answers_are_not_stored_in_history(loaded_assistant):
    loaded_assistant.llm = GeminiLLM(loaded_assistant.settings,
                                     client=FakeGenAI(lambda kw: make_response("", "SAFETY")))
    result = loaded_assistant.ask("How many vacation days?", "s2")
    assert result["answer"]["stop_reason"] == "refusal"
    assert loaded_assistant.conversations.history("s2") == []


def test_missing_api_key_becomes_a_clear_error(settings, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    llm = GeminiLLM(settings.with_overrides(gemini_api_key=None))
    with pytest.raises(LLMUnavailableError, match="GEMINI_API_KEY"):
        llm.answer("q", [], _chunks(1))


@pytest.mark.parametrize("code,message,expected,match", [
    (400, "API key not valid. Please pass a valid API key.", LLMUnavailableError, "API key"),
    (403, "Permission denied", LLMUnavailableError, "403"),
    (429, "Resource exhausted", ProviderError, "rate limit"),
    (404, "models/nope is not found", ProviderError, "404"),
])
def test_api_errors_are_mapped(settings, code, message, expected, match):
    def fail(kw):
        raise errors.ClientError(code, {"error": {"code": code, "message": message, "status": "X"}})

    llm = GeminiLLM(settings, client=FakeGenAI(fail))
    with pytest.raises(expected, match=match):
        llm.answer("q", [], _chunks(1))


def test_server_and_network_errors_are_provider_errors(settings):
    def server(kw):
        raise errors.ServerError(503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}})

    with pytest.raises(ProviderError, match="503"):
        GeminiLLM(settings, client=FakeGenAI(server)).answer("q", [], _chunks(1))

    def network(kw):
        raise ConnectionError("connection refused")

    with pytest.raises(ProviderError, match="Could not reach"):
        GeminiLLM(settings, client=FakeGenAI(network)).answer("q", [], _chunks(1))
