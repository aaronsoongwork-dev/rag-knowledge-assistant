"""FastAPI backend + static web UI.

Run:  uvicorn app.main:app --reload     then open http://127.0.0.1:8000
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import load_settings
from app.models import (
    DocumentTooLargeError,
    IndexMismatchError,
    LLMUnavailableError,
    ProviderError,
    RAGError,
    UnsupportedDocumentError,
)
from app.pipeline import KnowledgeAssistant
from app.retrieval import MODES

log = logging.getLogger("rag")
STATIC_DIR = Path(__file__).parent / "static"


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    mode: str = "hybrid"
    rerank: bool = True
    top_k: int | None = Field(default=None, ge=1, le=50)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, max_length=64)


def create_app(assistant: KnowledgeAssistant | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.assistant = assistant or KnowledgeAssistant(load_settings())
        yield
        app.state.assistant.close()

    app = FastAPI(title="Enterprise Knowledge Assistant", version="1.0.0", lifespan=lifespan)

    @app.exception_handler(RAGError)
    async def rag_error_handler(_: Request, exc: RAGError):
        status = 400
        if isinstance(exc, DocumentTooLargeError):
            status = 413
        elif isinstance(exc, IndexMismatchError):
            status = 409
        elif isinstance(exc, LLMUnavailableError):
            status = 503
        elif isinstance(exc, ProviderError):
            status = 502
        elif isinstance(exc, UnsupportedDocumentError):
            status = 415
        if status >= 500:
            log.warning("%s: %s", type(exc).__name__, exc)
        return JSONResponse(status_code=status, content={"detail": str(exc)})

    def get(request: Request) -> KnowledgeAssistant:
        return request.app.state.assistant

    @app.get("/api/status")
    def status(request: Request):
        return get(request).status()

    @app.get("/api/documents")
    def list_documents(request: Request):
        return {"documents": [d.to_dict() for d in get(request).list_documents()]}

    @app.post("/api/documents")
    def upload_documents(request: Request, files: list[UploadFile] = File(...)):
        assistant = get(request)
        limit = assistant.settings.max_upload_mb * 1024 * 1024
        results = []
        for upload in files:
            name = upload.filename or "document"
            data = upload.file.read(limit + 1)  # read at most one byte past the limit
            try:
                results.append({"filename": name, "ok": True, **assistant.ingest(name, data).to_dict()})
            except (UnsupportedDocumentError, DocumentTooLargeError) as exc:
                results.append({"filename": name, "ok": False, "error": str(exc)})
        return {"results": results}

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: str, request: Request):
        if not get(request).delete_document(doc_id):
            raise HTTPException(status_code=404, detail="Document not found")
        return {"deleted": doc_id}

    @app.post("/api/search")
    def search(body: SearchRequest, request: Request):
        if body.mode not in MODES:
            raise HTTPException(status_code=422, detail=f"mode must be one of {list(MODES)}")
        result = get(request).search(body.query, mode=body.mode, rerank=body.rerank, top_k=body.top_k)
        return result.to_dict()

    @app.post("/api/chat")
    def chat(body: ChatRequest, request: Request):
        try:
            return get(request).ask(body.question, body.session_id)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.delete("/api/chat/{session_id}")
    def reset_chat(session_id: str, request: Request):
        get(request).reset_conversation(session_id)
        return {"reset": session_id}

    @app.post("/api/reindex")
    def reindex(request: Request):
        return get(request).reindex()

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
