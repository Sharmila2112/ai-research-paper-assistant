"""Tests for PDF text extraction and cleaning (no network, no models)."""

import fitz  # PyMuPDF
import pytest

from pdf_processor import PDFProcessor

LONG_LINE = "Transformers use self-attention to model long-range dependencies in text. "


def _make_pdf(path, pages):
    """Write a small PDF where each item in `pages` is one page of text."""
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(50, 50, 550, 800), text, fontsize=10)
    doc.save(str(path))
    doc.close()


def test_clean_text_collapses_whitespace_and_control_chars():
    processor = PDFProcessor()
    raw = "Title\n\n\n\nBody   text\x00 here  "
    assert processor.clean_text(raw) == "Title\n\nBody text here"


def test_process_pdf_extracts_pages_with_metadata(tmp_path):
    pdf = tmp_path / "attention_paper.pdf"
    _make_pdf(pdf, ["Attention Is All You Need\n" + LONG_LINE * 3, LONG_LINE * 4])

    pages = PDFProcessor().process_pdf(str(pdf))

    assert len(pages) == 2
    first = pages[0].metadata
    assert first["filename"] == "attention_paper.pdf"
    assert first["page_number"] == 1
    assert first["total_pages"] == 2
    assert first["title"] == "Attention Is All You Need"
    assert pages[1].metadata["page_number"] == 2


def test_title_is_largest_font_text_not_a_notice_above_it(tmp_path):
    pdf = tmp_path / "arxiv_style.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 40), "Provided proper attribution is provided, permission is granted", fontsize=7)
    page.insert_text((50, 90), "Attention Is All You Need", fontsize=18)
    page.insert_textbox(fitz.Rect(50, 120, 550, 800), LONG_LINE * 4, fontsize=10)
    doc.save(str(pdf))
    doc.close()

    pages = PDFProcessor().process_pdf(str(pdf))
    assert pages[0].metadata["title"] == "Attention Is All You Need"


def test_process_pdf_skips_near_empty_pages(tmp_path):
    pdf = tmp_path / "paper.pdf"
    _make_pdf(pdf, [LONG_LINE * 3, "12", LONG_LINE * 3])

    pages = PDFProcessor(min_page_chars=50).process_pdf(str(pdf))

    assert [p.metadata["page_number"] for p in pages] == [1, 3]


def test_process_pdf_without_text_raises(tmp_path):
    pdf = tmp_path / "scanned.pdf"
    _make_pdf(pdf, [""])

    with pytest.raises(ValueError, match="No extractable text"):
        PDFProcessor().process_pdf(str(pdf))


def test_process_pdf_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        PDFProcessor().process_pdf(str(tmp_path / "missing.pdf"))
