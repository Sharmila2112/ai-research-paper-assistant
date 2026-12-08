"""Tests for page -> chunk splitting and chunk metadata."""

from chunking import DocumentChunker
from pdf_processor import PageDocument


def _page(text, page_number, filename="paper.pdf"):
    return PageDocument(
        page_content=text,
        metadata={"filename": filename, "page_number": page_number, "title": "Paper"},
    )


def test_chunks_respect_size_and_keep_metadata():
    text = " ".join(f"Sentence number {i} about retrieval." for i in range(200))
    chunker = DocumentChunker(chunk_size=300, chunk_overlap=50)

    chunks = chunker.chunk_pages([_page(text, 3)])

    assert len(chunks) > 1
    assert all(len(c.page_content) <= 300 for c in chunks)
    assert all(c.metadata["page_number"] == 3 for c in chunks)
    assert all(c.metadata["title"] == "Paper" for c in chunks)


def test_chunk_ids_are_unique_and_deterministic():
    pages = [_page("alpha " * 300, 1), _page("beta " * 300, 2)]
    chunker = DocumentChunker(chunk_size=200, chunk_overlap=20)

    first = [c.metadata["chunk_id"] for c in chunker.chunk_pages(pages)]
    second = [c.metadata["chunk_id"] for c in chunker.chunk_pages(pages)]

    assert first == second, "IDs must be stable so re-indexing upserts, not duplicates"
    assert len(set(first)) == len(first)
    assert first[0] == "paper.pdf__page1__chunk0"


def test_chunking_does_not_mutate_source_page_metadata():
    page = _page("gamma " * 300, 1)
    DocumentChunker(chunk_size=200, chunk_overlap=20).chunk_pages([page])
    assert "chunk_id" not in page.metadata
