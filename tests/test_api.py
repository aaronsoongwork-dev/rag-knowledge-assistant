import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import SAMPLE_DOCS


@pytest.fixture
def client(assistant):
    with TestClient(create_app(assistant)) as c:
        yield c


def upload(client, *names):
    files = [("files", (n, (SAMPLE_DOCS / n).read_bytes(), "application/octet-stream")) for n in names]
    return client.post("/api/documents", files=files)


def test_ui_is_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Knowledge Assistant" in r.text
    assert client.get("/static/app.js").status_code == 200


def test_upload_list_search_chat_delete_flow(client):
    r = upload(client, "employee_handbook.md", "atlas_product_spec.pdf")
    assert r.status_code == 200
    results = r.json()["results"]
    assert all(x["ok"] and not x["duplicate"] for x in results)

    docs = client.get("/api/documents").json()["documents"]
    assert {d["filename"] for d in docs} == {"employee_handbook.md", "atlas_product_spec.pdf"}

    s = client.post("/api/search", json={"query": "API rate limit", "mode": "hybrid"}).json()
    assert s["chunks"][0]["chunk"]["filename"] == "atlas_product_spec.pdf"
    assert s["chunks"][0]["chunk"]["location"] == "p. 2"

    chat = client.post("/api/chat", json={"question": "How many vacation days?"}).json()
    assert chat["session_id"] and chat["answer"]["sources"]
    follow = client.post("/api/chat", json={"question": "And for contractors?", "session_id": chat["session_id"]})
    assert follow.status_code == 200 and follow.json()["standalone_query"] != "And for contractors?"
    assert client.delete(f"/api/chat/{chat['session_id']}").status_code == 200

    pdf_id = next(d["id"] for d in docs if d["filename"] == "atlas_product_spec.pdf")
    assert client.delete(f"/api/documents/{pdf_id}").status_code == 200
    assert client.delete(f"/api/documents/{pdf_id}").status_code == 404
    assert client.get("/api/status").json()["documents"] == 1


def test_upload_reports_per_file_errors_and_duplicates(client):
    r = client.post("/api/documents", files=[
        ("files", ("bad.exe", b"MZ", "application/octet-stream")),
        ("files", ("ok.txt", b"Travel policy: book economy class.", "text/plain")),
        ("files", ("dup.txt", b"Travel policy: book economy class.", "text/plain")),
    ])
    results = r.json()["results"]
    assert results[0]["ok"] is False and "Unsupported" in results[0]["error"]
    assert results[1]["ok"] and not results[1]["duplicate"]
    assert results[2]["ok"] and results[2]["duplicate"]


def test_validation_and_error_mapping(client, assistant, monkeypatch):
    assert client.post("/api/search", json={"query": "x", "mode": "nope"}).status_code == 422
    assert client.post("/api/chat", json={"question": ""}).status_code == 422

    from app.models import LLMUnavailableError

    upload(client, "employee_handbook.md")

    def no_llm(*a, **k):
        raise LLMUnavailableError("No Claude credentials found.")

    monkeypatch.setattr(assistant.llm, "answer", no_llm)
    r = client.post("/api/chat", json={"question": "vacation days?"})
    assert r.status_code == 503 and "credentials" in r.json()["detail"]


def test_reindex_endpoint(client):
    upload(client, "it_security_policy.txt")
    r = client.post("/api/reindex")
    assert r.status_code == 200 and r.json()["chunks"] > 0
