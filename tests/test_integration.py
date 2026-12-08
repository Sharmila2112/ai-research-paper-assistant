"""End-to-end: upload a PDF through the API, then retrieve with the real
BGE model, ChromaDB and BM25 (no fakes, no LLM).

Skipped automatically when the heavy dependencies are not installed
(e.g. in the lightweight CI job). Run locally with: pytest tests/test_integration.py
"""

import pytest

pytest.importorskip("sentence_transformers")
pytest.importorskip("langchain_chroma")

import fitz  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402
from config import config  # noqa: E402

PAGES = [
    "A Study of Efficient Transformers\n" + "We introduce a sequence model built only on attention. " * 6,
    "Training. The model was trained for three days on eight NVIDIA P100 graphics cards "
    "using the Adam optimizer with a warmup schedule. " * 3,
    "Results. On the English-German translation benchmark the model reaches 28.4 BLEU, "
    "outperforming previous ensembles. " * 3,
]


@pytest.fixture
def client(tmp_path, monkeypatch):
    from vector_store import VectorStoreManager

    monkeypatch.setattr(config, "CHROMA_PERSIST_DIR", str(tmp_path / "chroma"))
    monkeypatch.setattr(config, "CHROMA_COLLECTION_NAME", "integration")
    store = VectorStoreManager()
    api.app.dependency_overrides = {api.get_vs: lambda: store}
    yield TestClient(api.app)
    api.app.dependency_overrides = {}


def _pdf_bytes():
    doc = fitz.open()
    for text in PAGES:
        doc.new_page().insert_textbox(fitz.Rect(50, 50, 550, 800), text, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_upload_then_search_finds_the_right_page(client, mode):
    up = client.post("/papers", files=[("files", ("efficient.pdf", _pdf_bytes(), "application/pdf"))])
    assert up.status_code == 201, up.text
    assert up.json()["indexed"][0]["pages"] == 3

    hw = client.post("/search", json={"query": "What GPUs were used for training?", "k": 1, "mode": mode}).json()
    assert hw["results"][0]["page"] == 2

    bleu = client.post("/search", json={"query": "translation quality score", "k": 1, "mode": mode}).json()
    assert bleu["results"][0]["page"] == 3


def test_reupload_replaces_chunks_and_delete_removes_them(client):
    files = [("files", ("efficient.pdf", _pdf_bytes(), "application/pdf"))]
    first = client.post("/papers", files=files).json()["indexed"][0]["chunks"]
    client.post("/papers", files=files)
    assert client.get("/papers").json() == [{"filename": "efficient.pdf", "title": "A Study of Efficient Transformers"}]
    assert client.delete("/papers/efficient.pdf").json()["deleted_chunks"] == first
    assert client.post("/search", json={"query": "GPUs", "mode": "hybrid"}).json()["results"] == []
