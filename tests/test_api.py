"""REST API tests with fake dependencies (no embedding model, no LLM, no API key)."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

import api
from ingest import IngestResult


class FakeStore:
    def __init__(self):
        self.papers = {"attention.pdf": "Attention Is All You Need"}
        self.search_calls = []

    def get_paper_titles(self):
        return dict(self.papers)

    def delete_paper(self, filename):
        return 7 if self.papers.pop(filename, None) else 0

    def search(self, query, k, filenames=None, mode="hybrid"):
        self.search_calls.append((query, k, filenames, mode))
        return [Document(page_content="We used 8 NVIDIA P100 GPUs.",
                         metadata={"filename": "attention.pdf", "title": "Attention Is All You Need",
                                   "page_number": 7})]


@dataclass
class FakeQA:
    question: str
    answer: str = "Eight P100 GPUs [Attention, p.7]."
    sources: tuple = ('"Attention Is All You Need" — Page 7 [attention.pdf]',)
    retrieved_chunks: int = 5


@pytest.fixture
def store():
    return FakeStore()


@pytest.fixture
def client(store):
    def fake_index(path, filename, vs):
        with open(path, "rb") as fh:
            assert fh.read(4) == b"%PDF"
        return IngestResult(filename=filename, title="Uploaded", pages=3, chunks=9)

    chain = SimpleNamespace(ask=lambda q, filenames=None: FakeQA(question=q))
    summarizer = SimpleNamespace(summarize=lambda fn, title=None: SimpleNamespace(
        filename=fn, title=title, full_summary="## Research Problem\n...", sources=["p1"]))

    api.app.dependency_overrides = {
        api.get_vs: lambda: store,
        api.get_index_fn: lambda: fake_index,
        api.get_chain: lambda: chain,
        api.get_summarizer_dep: lambda: summarizer,
    }
    yield TestClient(api.app)
    api.app.dependency_overrides = {}


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and "llm_configured" in body


def test_list_papers(client):
    assert client.get("/papers").json() == [{"filename": "attention.pdf", "title": "Attention Is All You Need"}]


def test_upload_valid_pdf_and_reject_bad_files(client):
    files = [
        ("files", ("paper.pdf", b"%PDF-1.7 fake", "application/pdf")),
        ("files", ("notes.txt", b"hello", "text/plain")),
        ("files", ("fake.pdf", b"not a pdf", "application/pdf")),
    ]
    resp = client.post("/papers", files=files)
    assert resp.status_code == 201
    body = resp.json()
    assert body["indexed"] == [{"filename": "paper.pdf", "title": "Uploaded", "pages": 3, "chunks": 9}]
    assert {f["filename"] for f in body["failed"]} == {"notes.txt", "fake.pdf"}


def test_upload_strips_client_path(client):
    resp = client.post("/papers", files=[("files", ("../../etc/evil.pdf", b"%PDF-1.4", "application/pdf"))])
    assert resp.json()["indexed"][0]["filename"] == "evil.pdf"


def test_upload_only_bad_files_returns_400(client):
    resp = client.post("/papers", files=[("files", ("a.txt", b"x", "text/plain"))])
    assert resp.status_code == 400


def test_delete_paper(client):
    assert client.delete("/papers/attention.pdf").json() == {"filename": "attention.pdf", "deleted_chunks": 7}
    assert client.delete("/papers/attention.pdf").status_code == 404


def test_search_returns_cited_chunks(client, store):
    resp = client.post("/search", json={"query": "What GPUs?", "k": 3, "mode": "bm25"})
    assert resp.status_code == 200
    assert resp.json()["results"][0] == {
        "filename": "attention.pdf", "title": "Attention Is All You Need",
        "page": 7, "text": "We used 8 NVIDIA P100 GPUs.",
    }
    assert store.search_calls == [("What GPUs?", 3, None, "bm25")]


@pytest.mark.parametrize("payload", [
    {"query": ""}, {"query": "x", "k": 0}, {"query": "x", "k": 50}, {"query": "x", "mode": "magic"},
])
def test_search_validation(client, payload):
    assert client.post("/search", json=payload).status_code == 422


def test_ask(client):
    body = client.post("/ask", json={"question": "What GPUs?"}).json()
    assert body["answer"].startswith("Eight P100")
    assert body["sources"] and body["retrieved_chunks"] == 5


def test_ask_and_summary_without_llm_key_return_503(client, monkeypatch):
    # Use the real dependency functions: they must refuse before importing any LLM client.
    del api.app.dependency_overrides[api.get_chain]
    del api.app.dependency_overrides[api.get_summarizer_dep]
    monkeypatch.setattr(api.config, "GOOGLE_API_KEY", "")
    resp = client.post("/ask", json={"question": "x"})
    assert resp.status_code == 503 and "GOOGLE_API_KEY" in resp.json()["detail"]
    assert client.post("/summary", json={"filename": "attention.pdf"}).status_code == 503


def test_summary(client):
    assert client.post("/summary", json={"filename": "missing.pdf"}).status_code == 404
    body = client.post("/summary", json={"filename": "attention.pdf"}).json()
    assert body["title"] == "Attention Is All You Need"
    assert body["summary"].startswith("## Research Problem")
