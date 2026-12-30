import io

import docx
import pymupdf
import pytest

from app.ingestion import chunk_sections, load_document
from app.models import Section, UnsupportedDocumentError


def make_pdf(pages: list[str]) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(50, 50, 550, 800), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def test_pdf_keeps_page_numbers_and_skips_blank_pages():
    sections = load_document("spec.pdf", make_pdf(["Alpha page one text.", "", "Gamma page three text."]))
    assert [(s.page, s.text) for s in sections] == [(1, "Alpha page one text."), (3, "Gamma page three text.")]


def test_pdf_without_text_is_rejected():
    with pytest.raises(UnsupportedDocumentError, match="scanned PDF"):
        load_document("scan.pdf", make_pdf(["", ""]))


def test_corrupt_pdf_is_rejected():
    with pytest.raises(UnsupportedDocumentError, match="Could not open PDF"):
        load_document("broken.pdf", b"this is not a pdf")


def test_docx_sections_follow_headings_and_include_tables():
    d = docx.Document()
    d.add_paragraph("Intro paragraph before any heading.")
    d.add_heading("Leave policy", level=1)
    d.add_paragraph("Employees get 20 days.")
    table = d.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Type", "Days"
    table.rows[1].cells[0].text, table.rows[1].cells[1].text = "Sick", "10"
    d.add_heading("Expenses", level=1)
    d.add_paragraph("Submit within 30 days.")
    buf = io.BytesIO()
    d.save(buf)

    sections = load_document("policy.docx", buf.getvalue())
    assert [s.heading for s in sections] == [None, "Leave policy", "Expenses"]
    assert "Type | Days\nSick | 10" in sections[1].text
    assert sections[2].text == "Submit within 30 days."


def test_markdown_headings_become_sections_but_not_inside_code_blocks():
    md = "# Title\nIntro.\n\n## Part A\nAlpha.\n```\n# not a heading\n```\n## Part B\nBeta.\n"
    sections = load_document("notes.md", md.encode())
    assert [s.heading for s in sections] == ["Title", "Part A", "Part B"]
    assert "# not a heading" in sections[1].text


def test_plain_text_caps_headings_and_encodings():
    text = "POLICY TITLE\nOwner: CISO.\n\n1. PASSWORDS\nUse 14 characters.\n"
    sections = load_document("policy.txt", text.encode("utf-8"))
    assert [s.heading for s in sections] == ["POLICY TITLE", "1. PASSWORDS"]
    utf16 = load_document("u16.txt", "café policy text".encode("utf-16"))
    assert utf16[0].text == "café policy text"
    latin = load_document("latin.txt", "naïve résumé".encode("latin-1"))
    assert latin[0].text == "naïve résumé"


@pytest.mark.parametrize("name,data", [("image.png", b"\x89PNG"), ("empty.txt", b""), ("blank.txt", b"  \n ")])
def test_unsupported_or_empty_files(name, data):
    with pytest.raises(UnsupportedDocumentError):
        load_document(name, data)


def test_chunker_respects_size_overlap_and_section_boundaries():
    long_text = " ".join(f"Sentence number {i} about the travel policy." for i in range(200))
    sections = [Section(text=long_text, page=1), Section(text="Short page two.", page=2)]
    chunks = chunk_sections(sections, doc_id="doc1", filename="f.pdf", chunk_size=500, chunk_overlap=100)
    assert all(len(c.text) <= 500 for c in chunks)
    assert chunks[-1].page == 2 and chunks[-1].text == "Short page two."
    assert all(c.page == 1 for c in chunks[:-1])
    # consecutive chunks overlap
    assert chunks[0].text[-40:] in chunks[1].text
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert len({c.id for c in chunks}) == len(chunks)
    assert chunks[0].location == "p. 1"
    assert chunks[0].search_text.startswith("f.pdf\n")
