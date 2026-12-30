"""Split Sections into overlapping chunks with LangChain's RecursiveCharacterTextSplitter.

Chunks never cross a page or heading boundary, so every chunk has one precise location to cite.
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.models import Chunk, Section


def make_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        keep_separator="end",
        strip_whitespace=True,
    )


def chunk_sections(
    sections: list[Section],
    *,
    doc_id: str,
    filename: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    splitter = make_splitter(chunk_size, chunk_overlap)
    chunks: list[Chunk] = []
    for section in sections:
        for piece in splitter.split_text(section.text):
            piece = piece.strip()
            if not piece:
                continue
            index = len(chunks)
            chunks.append(
                Chunk(
                    id=f"{doc_id}-{index:05d}",
                    doc_id=doc_id,
                    filename=filename,
                    chunk_index=index,
                    text=piece,
                    page=section.page,
                    heading=section.heading,
                )
            )
    return chunks
