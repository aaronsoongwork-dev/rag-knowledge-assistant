"""Turn uploaded files (PDF, DOCX, TXT, MD) into Sections that keep page / heading information.

Keeping the page number or heading with each piece of text is what lets the assistant cite
"Employee Handbook, p. 4" instead of just "Employee Handbook".
"""

from __future__ import annotations

import io
import re
from pathlib import PurePath

from app.models import Section, UnsupportedDocumentError
from app.text_utils import normalize_whitespace

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def file_extension(filename: str) -> str:
    return PurePath(filename).suffix.lower()


def load_document(filename: str, data: bytes) -> list[Section]:
    ext = file_extension(filename)
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDocumentError(
            f"Unsupported file type '{ext or filename}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    if not data:
        raise UnsupportedDocumentError(f"'{filename}' is empty.")

    if ext == ".pdf":
        sections = _load_pdf(data)
    elif ext == ".docx":
        sections = _load_docx(data)
    elif ext == ".md":
        sections = _load_markdown(_decode_text(data))
    else:
        sections = _load_plain_text(_decode_text(data))

    sections = [s for s in sections if s.text.strip()]
    if not sections:
        raise UnsupportedDocumentError(
            f"No extractable text found in '{filename}'"
            + (" (it may be a scanned PDF; OCR is not supported)." if ext == ".pdf" else ".")
        )
    return sections


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            text = data.decode(encoding)
            if encoding == "utf-16" and not data.startswith((b"\xff\xfe", b"\xfe\xff")):
                continue
            return text
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1")


def _load_pdf(data: bytes) -> list[Section]:
    import pymupdf  # PyMuPDF

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # PyMuPDF raises several error types for corrupt files
        raise UnsupportedDocumentError(f"Could not open PDF: {exc}") from exc

    sections: list[Section] = []
    with doc:
        if doc.needs_pass:
            raise UnsupportedDocumentError("The PDF is password-protected.")
        for page_number, page in enumerate(doc, start=1):
            paragraphs = []
            # "blocks" groups lines into paragraphs; tuple index 6 is the block type (0 = text).
            for block in page.get_text("blocks", sort=True):
                if block[6] != 0:
                    continue
                raw = block[4]
                raw = re.sub(r"(\w)-\n(\w)", r"\1\2", raw)  # re-join hyphenated line breaks
                paragraph = normalize_whitespace(raw.replace("\n", " "))
                if paragraph:
                    paragraphs.append(paragraph)
            text = "\n\n".join(paragraphs)
            if text:
                sections.append(Section(text=text, page=page_number))
    return sections


def _load_docx(data: bytes) -> list[Section]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise UnsupportedDocumentError(f"Could not open DOCX: {exc}") from exc

    sections: list[Section] = []
    heading: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        text = normalize_whitespace("\n\n".join(buffer))
        if text:
            sections.append(Section(text=text, heading=heading))
        buffer.clear()

    for item in document.iter_inner_content():
        if isinstance(item, Paragraph):
            text = item.text.strip()
            if not text:
                continue
            style = (item.style.name if item.style is not None else "") or ""
            if style.startswith("Heading") or style == "Title":
                flush()
                heading = text
            else:
                buffer.append(text)
        elif isinstance(item, Table):
            rows = []
            for row in item.rows:
                cells: list[str] = []
                for cell in row.cells:
                    value = cell.text.strip()
                    if not cells or cells[-1] != value:  # merged cells repeat their text
                        cells.append(value)
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                buffer.append("\n".join(rows))
    flush()
    return sections


def _is_plain_heading(line: str) -> bool:
    """Heuristic for headings in plain text: a short ALL-CAPS line such as '3. DEVICES'."""
    line = line.strip()
    letters = [ch for ch in line if ch.isalpha()]
    return (
        3 <= len(letters)
        and len(line) <= 80
        and line == line.upper()
        and not line.endswith((".", ",", ";", ":"))
    )


def _load_plain_text(text: str) -> list[Section]:
    lines = text.splitlines()
    if not any(_is_plain_heading(line) for line in lines):
        body = normalize_whitespace(text)
        return [Section(text=body)] if body else []
    sections: list[Section] = []
    heading: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        body = normalize_whitespace("\n".join(buffer))
        if body:
            sections.append(Section(text=body, heading=heading))
        buffer.clear()

    for line in lines:
        if _is_plain_heading(line):
            flush()
            heading = line.strip()
        else:
            buffer.append(line)
    flush()
    return sections


def _load_markdown(text: str) -> list[Section]:
    sections: list[Section] = []
    heading: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        body = normalize_whitespace("\n".join(buffer))
        if body:
            sections.append(Section(text=body, heading=heading))
        buffer.clear()

    in_code_block = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code_block = not in_code_block
        match = None if in_code_block else _MD_HEADING_RE.match(line)
        if match:
            flush()
            heading = match.group(2).strip()
        else:
            buffer.append(line)
    flush()
    return sections
