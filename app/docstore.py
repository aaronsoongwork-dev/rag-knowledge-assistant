"""SQLite store for documents, chunk text and index metadata.

The docstore is the source of truth for chunk text. Vector stores keep only vectors (+ metadata),
the BM25 index is rebuilt from here on start-up, and citations are resolved against it.
"""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app.models import Chunk, Document

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id          TEXT PRIMARY KEY,
    filename    TEXT NOT NULL,
    file_type   TEXT NOT NULL,
    sha256      TEXT NOT NULL UNIQUE,
    size_bytes  INTEGER NOT NULL,
    num_chunks  INTEGER NOT NULL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id          TEXT PRIMARY KEY,
    doc_id      TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    text        TEXT NOT NULL,
    page        INTEGER,
    heading     TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS vectors (
    chunk_id    TEXT PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    vector      BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class DocStore:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    # ---- documents -------------------------------------------------------------------------
    def add_document(self, *, doc_id: str, filename: str, file_type: str, sha256: str,
                     size_bytes: int, chunks: list[Chunk]) -> Document:
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO documents (id, filename, file_type, sha256, size_bytes, num_chunks, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (doc_id, filename, file_type, sha256, size_bytes, len(chunks), created_at),
            )
            conn.executemany(
                "INSERT INTO chunks (id, doc_id, chunk_index, text, page, heading) VALUES (?, ?, ?, ?, ?, ?)",
                [(c.id, c.doc_id, c.chunk_index, c.text, c.page, c.heading) for c in chunks],
            )
        return Document(doc_id, filename, file_type, sha256, size_bytes, len(chunks), created_at)

    def get_document(self, doc_id: str) -> Document | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return _row_to_document(row) if row else None

    def get_document_by_hash(self, sha256: str) -> Document | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
        return _row_to_document(row) if row else None

    def list_documents(self) -> list[Document]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM documents ORDER BY created_at, filename").fetchall()
        return [_row_to_document(r) for r in rows]

    def delete_document(self, doc_id: str) -> list[str]:
        """Delete a document and its chunks/vectors; returns the deleted chunk ids."""
        with self.transaction() as conn:
            ids = [r["id"] for r in conn.execute("SELECT id FROM chunks WHERE doc_id = ?", (doc_id,))]
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return ids

    # ---- chunks ----------------------------------------------------------------------------
    def all_chunks(self) -> list[Chunk]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT c.*, d.filename FROM chunks c JOIN documents d ON d.id = c.doc_id"
                " ORDER BY d.created_at, c.doc_id, c.chunk_index"
            ).fetchall()
        return [_row_to_chunk(r) for r in rows]

    def get_chunks(self, ids: list[str]) -> dict[str, Chunk]:
        if not ids:
            return {}
        out: dict[str, Chunk] = {}
        with self._lock:
            for start in range(0, len(ids), 500):  # stay below SQLite's variable limit
                batch = ids[start:start + 500]
                placeholders = ",".join("?" * len(batch))
                rows = self._conn.execute(
                    f"SELECT c.*, d.filename FROM chunks c JOIN documents d ON d.id = c.doc_id"
                    f" WHERE c.id IN ({placeholders})",
                    batch,
                ).fetchall()
                out.update({r["id"]: _row_to_chunk(r) for r in rows})
        return out

    def count_chunks(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    # ---- local vectors ---------------------------------------------------------------------
    def save_vectors(self, items: list[tuple[str, bytes]]) -> None:
        with self.transaction() as conn:
            conn.executemany("INSERT OR REPLACE INTO vectors (chunk_id, vector) VALUES (?, ?)", items)

    def load_vectors(self) -> list[tuple[str, bytes]]:
        with self._lock:
            return [(r["chunk_id"], r["vector"]) for r in self._conn.execute("SELECT chunk_id, vector FROM vectors")]

    def delete_vectors(self, chunk_ids: list[str]) -> None:
        with self.transaction() as conn:
            conn.executemany("DELETE FROM vectors WHERE chunk_id = ?", [(i,) for i in chunk_ids])

    def clear_vectors(self) -> None:
        with self.transaction() as conn:
            conn.execute("DELETE FROM vectors")

    # ---- meta ------------------------------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self.transaction() as conn:
            conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))


def _row_to_document(row: sqlite3.Row) -> Document:
    return Document(
        id=row["id"], filename=row["filename"], file_type=row["file_type"], sha256=row["sha256"],
        size_bytes=row["size_bytes"], num_chunks=row["num_chunks"], created_at=row["created_at"],
    )


def _row_to_chunk(row: sqlite3.Row) -> Chunk:
    return Chunk(
        id=row["id"], doc_id=row["doc_id"], filename=row["filename"], chunk_index=row["chunk_index"],
        text=row["text"], page=row["page"], heading=row["heading"],
    )
