import pytest

from app.embeddings import HashingEmbedder
from app.evaluation import evaluate, load_dataset
from app.llm import NO_CONTEXT_ANSWER, ClaudeLLM, parse_answer
from app.models import DocumentTooLargeError, IndexMismatchError, LLMUnavailableError, UnsupportedDocumentError
from app.pipeline import KnowledgeAssistant
from tests.conftest import ROOT, FakeAnthropic, make_message, text_block


def test_ingest_dedup_and_status(loaded_assistant):
    status = loaded_assistant.status()
    assert status["documents"] == 4 and status["chunks"] > 10
    assert status["index_stale"] is False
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
    # every labelled answer must exist in the corpus, otherwise the eval is broken
    chunks = loaded_assistant.docstore.all_chunks()
    for item in items:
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
                               llm=ClaudeLLM(settings, client=fake_client))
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


def test_ask_sends_documents_with_citations_and_maps_sources(loaded_assistant, fake_client):
    result = loaded_assistant.ask("How many vacation days do new employees get?")
    call = fake_client.calls[-1]
    assert call["model"] == "claude-opus-5-5"
    assert call["fallbacks"] == "default" and call["betas"] == ["server-side-fallback-2026-07-01"]
    assert call["output_config"] == {"effort": "medium"}
    assert "thinking" not in call and "temperature" not in call
    content = call["messages"][0]["content"]
    docs = [b for b in content if b["type"] == "document"]
    assert len(docs) == len(result["retrieval"]["chunks"])
    assert all(d["citations"] == {"enabled": True} and d["source"]["data"] for d in docs)
    assert content[-1]["type"] == "text" and content[-1]["text"].endswith("How many vacation days do new employees get?")

    answer = result["answer"]
    assert answer["text"] == "New employees get 20 days of PTO per year[1], accrued monthly.[1][2]"
    assert [s["number"] for s in answer["sources"]] == [1, 2]
    first_chunk = result["retrieval"]["chunks"][0]["chunk"]
    assert answer["sources"][0]["chunk_id"] == first_chunk["id"]
    assert answer["sources"][0]["quotes"] == ["20 days of paid time off", "accrued at 1.67 days per month"]
    assert result["standalone_query"] == result["question"]  # first turn: no rewrite call
    assert len(fake_client.calls) == 1


def test_follow_up_rewrites_query_with_history(loaded_assistant, fake_client):
    first = loaded_assistant.ask("How many vacation days do new employees get?")
    second = loaded_assistant.ask("What about contractors?", first["session_id"])
    rewrite_call, answer_call = fake_client.calls[-2], fake_client.calls[-1]
    assert rewrite_call["output_config"] == {"effort": "low"}
    assert "How many vacation days" in rewrite_call["messages"][0]["content"]
    assert second["standalone_query"] == "How many PTO days do contractors get?"
    assert second["retrieval"]["query"] == "How many PTO days do contractors get?"
    text = answer_call["messages"][0]["content"][-1]["text"]
    assert "<conversation_history>" in text and "Assistant: New employees get 20 days" in text
    assert "[1]" not in text  # history stores the answer without citation markers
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


def test_parse_answer_handles_refusal_max_tokens_and_bad_indexes():
    from app.models import Chunk

    chunks = [Chunk(id="c0", doc_id="d", filename="a.txt", chunk_index=0, text="t")]
    refusal = make_message([], stop_reason="refusal",
                           stop_details={"type": "refusal", "category": "cyber", "explanation": "x"})
    parsed = parse_answer(refusal, chunks)
    assert parsed.text == "I can't help with that request." and "cyber" in parsed.notice

    cut = parse_answer(make_message([text_block("Partial", 0, 7)], stop_reason="max_tokens"), chunks)
    assert cut.text == "Partial[1]" and "cut off" in cut.notice  # index 7 is out of range: ignored

    fallback = make_message([
        {"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-opus-5"},
         "trigger": {"type": "refusal", "category": None}},
        text_block("Answer", 0),
    ])
    assert "fallback" in parse_answer(fallback, chunks).notice


def test_missing_credentials_become_a_clear_error(settings):
    class NoAuth:
        class beta:
            class messages:
                @staticmethod
                def create(**kw):
                    raise TypeError("Could not resolve authentication method. Expected one of api_key ...")

    llm = ClaudeLLM(settings, client=NoAuth())
    from app.models import Chunk

    with pytest.raises(LLMUnavailableError, match="ant auth login"):
        llm.answer("q", [], [Chunk(id="c", doc_id="d", filename="f", chunk_index=0, text="t")])


def test_fallbacks_can_be_disabled(settings):
    client = FakeAnthropic(lambda kw: make_message([text_block("ok")]))
    llm = ClaudeLLM(settings.with_overrides(use_refusal_fallbacks=False), client=client)
    from app.models import Chunk

    llm.answer("q", [], [Chunk(id="c", doc_id="d", filename="f", chunk_index=0, text="t")])
    assert "fallbacks" not in client.calls[0] and "betas" not in client.calls[0]
