"""Tests for context building, citations and multi-query retrieval.

The real vector store loads an embedding model and ChromaDB, so it is
replaced here by a small in-memory fake.
"""

import sys
import types

import pytest
from langchain_core.documents import Document


class FakeVectorStore:
    def __init__(self, docs_by_query):
        self.docs_by_query = docs_by_query
        self.calls = []

    def search(self, query, k=5, filenames=None, mode="hybrid"):
        self.calls.append((query, k, filenames, mode))
        return self.docs_by_query.get(query, [])[:k]


def _doc(text, filename, page, chunk_index=0, title="Paper A"):
    return Document(
        page_content=text,
        metadata={
            "filename": filename,
            "page_number": page,
            "title": title,
            "chunk_index": chunk_index,
            "chunk_id": f"{filename}__page{page}__chunk{chunk_index}",
        },
    )


@pytest.fixture
def retriever_module(monkeypatch):
    """Import retriever.py with a stub vector_store module."""
    store = FakeVectorStore({})
    stub = types.ModuleType("vector_store")
    stub.get_vector_store = lambda: store
    monkeypatch.setitem(sys.modules, "vector_store", stub)
    monkeypatch.delitem(sys.modules, "retriever", raising=False)
    import retriever

    return retriever, store


def test_retrieve_builds_labelled_context_and_deduplicated_citations(retriever_module):
    retriever, store = retriever_module
    store.docs_by_query["what is the loss?"] = [
        _doc("Cross-entropy loss.", "a.pdf", 4, 0),
        _doc("Label smoothing 0.1.", "a.pdf", 4, 1),
        _doc("Adam optimiser.", "a.pdf", 5, 0),
    ]

    result = retriever.PaperRetriever(k=3).retrieve("what is the loss?")

    assert len(result.chunks) == 3
    assert '[Context 1] (Paper: "Paper A", Page 4)' in result.context_text
    assert "Cross-entropy loss." in result.context_text
    # Two chunks share page 4, so only two citations remain.
    assert len(result.citations) == 2
    assert "Page 4" in result.citations[0] and "Page 5" in result.citations[1]


def test_retrieve_passes_paper_filter_k_and_mode(retriever_module):
    retriever, store = retriever_module
    retriever.PaperRetriever(k=5, mode="dense").retrieve("q", filenames=["a.pdf"], k=2)
    assert store.calls == [("q", 2, ["a.pdf"], "dense")]


def test_retrieve_for_section_deduplicates_chunks_across_queries(retriever_module):
    retriever, store = retriever_module
    shared = _doc("Shared methods chunk.", "a.pdf", 2, 0)
    store.docs_by_query["methods"] = [shared, _doc("Only methods.", "a.pdf", 3, 0)]
    store.docs_by_query["results"] = [shared, _doc("Only results.", "a.pdf", 7, 0)]

    result = retriever.PaperRetriever().retrieve_for_section(["methods", "results"])

    ids = [c.chunk_id for c in result.chunks]
    assert len(ids) == 3 and len(set(ids)) == 3


def test_retrieve_with_no_matches_returns_empty_result(retriever_module):
    retriever, _ = retriever_module
    result = retriever.PaperRetriever().retrieve("nothing")
    assert result.chunks == [] and result.citations == [] and result.context_text == ""
