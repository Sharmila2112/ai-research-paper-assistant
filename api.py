"""
api.py
------
FastAPI service exposing the RAG pipeline over HTTP.

Run:   uvicorn api:app --reload        (docs at http://localhost:8000/docs)

/search works without an LLM key (retrieval only); /ask and /summary need
GOOGLE_API_KEY.
"""

import os
import tempfile
from pathlib import Path
from typing import List, Optional

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from config import config
from hybrid_retrieval import RETRIEVAL_MODES

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB per PDF

app = FastAPI(
    title="AI Research Paper Assistant API",
    description="Upload research papers, search them and ask grounded, cited questions.",
    version="1.0.0",
)


# ---------------------------------------------------------------------------
# Dependencies (overridden in tests so no model or API key is needed)
# ---------------------------------------------------------------------------

def get_vs():
    from vector_store import get_vector_store
    return get_vector_store()


def _require_llm_key():
    """Fail fast with 503 before importing or building any LLM client."""
    if not config.GOOGLE_API_KEY:
        raise HTTPException(
            status_code=503,
            detail="GOOGLE_API_KEY is not set. /search works without it; /ask and /summary need it.",
        )


def get_chain():
    _require_llm_key()
    from rag_chain import get_rag_chain
    return get_rag_chain()


def get_summarizer_dep():
    _require_llm_key()
    from summarizer import get_summarizer
    return get_summarizer()


def get_index_fn():
    from ingest import index_pdf
    return index_pdf


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class Paper(BaseModel):
    filename: str
    title: str


class IndexedPaper(Paper):
    pages: int
    chunks: int


class UploadFailure(BaseModel):
    filename: str
    error: str


class UploadResponse(BaseModel):
    indexed: List[IndexedPaper]
    failed: List[UploadFailure]


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    filenames: Optional[List[str]] = None
    k: int = Field(config.TOP_K_RESULTS, ge=1, le=20)
    mode: str = Field(config.RETRIEVAL_MODE, description=f"One of {RETRIEVAL_MODES}")


class Chunk(BaseModel):
    filename: str
    title: str
    page: int
    text: str


class SearchResponse(BaseModel):
    query: str
    mode: str
    results: List[Chunk]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    filenames: Optional[List[str]] = None


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: List[str]
    retrieved_chunks: int


class SummaryRequest(BaseModel):
    filename: str


class SummaryResponse(BaseModel):
    filename: str
    title: str
    summary: str
    sources: List[str]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    return {"status": "ok", "llm_configured": bool(config.GOOGLE_API_KEY)}


@app.get("/papers", response_model=List[Paper])
def list_papers(vs=Depends(get_vs)):
    return [Paper(filename=fn, title=title) for fn, title in vs.get_paper_titles().items()]


@app.post("/papers", response_model=UploadResponse, status_code=201)
async def upload_papers(
    files: List[UploadFile] = File(...),
    vs=Depends(get_vs),
    index_pdf=Depends(get_index_fn),
):
    indexed, failed = [], []
    for upload in files:
        name = Path(upload.filename or "").name   # strip any client-supplied path
        if not name.lower().endswith(".pdf"):
            failed.append(UploadFailure(filename=name or "?", error="Only .pdf files are accepted."))
            continue
        data = await upload.read()
        if len(data) > MAX_UPLOAD_BYTES:
            failed.append(UploadFailure(filename=name, error="File larger than 25 MB."))
            continue
        if not data.startswith(b"%PDF"):
            failed.append(UploadFailure(filename=name, error="Not a valid PDF file."))
            continue

        fd, tmp_path = tempfile.mkstemp(suffix=".pdf")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            r = index_pdf(tmp_path, name, vs)
            indexed.append(IndexedPaper(filename=r.filename, title=r.title, pages=r.pages, chunks=r.chunks))
        except (ValueError, RuntimeError) as e:
            failed.append(UploadFailure(filename=name, error=str(e)))
        finally:
            os.unlink(tmp_path)

    if not indexed and failed:
        raise HTTPException(status_code=400, detail=[f.model_dump() for f in failed])
    return UploadResponse(indexed=indexed, failed=failed)


@app.delete("/papers/{filename}")
def delete_paper(filename: str, vs=Depends(get_vs)):
    deleted = vs.delete_paper(filename)
    if deleted == 0:
        raise HTTPException(status_code=404, detail=f"Paper '{filename}' is not indexed.")
    return {"filename": filename, "deleted_chunks": deleted}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, vs=Depends(get_vs)):
    if req.mode not in RETRIEVAL_MODES:
        raise HTTPException(status_code=422, detail=f"mode must be one of {RETRIEVAL_MODES}")
    docs = vs.search(req.query, k=req.k, filenames=req.filenames, mode=req.mode)
    results = [
        Chunk(
            filename=d.metadata.get("filename", "unknown"),
            title=d.metadata.get("title", d.metadata.get("filename", "unknown")),
            page=int(d.metadata.get("page_number", 0)),
            text=d.page_content,
        )
        for d in docs
    ]
    return SearchResponse(query=req.query, mode=req.mode, results=results)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, chain=Depends(get_chain)):
    try:
        result = chain.ask(req.question, filenames=req.filenames)
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))
    return AskResponse(
        question=result.question,
        answer=result.answer,
        sources=result.sources,
        retrieved_chunks=result.retrieved_chunks,
    )


@app.post("/summary", response_model=SummaryResponse)
def summary(req: SummaryRequest, vs=Depends(get_vs), summarizer=Depends(get_summarizer_dep)):
    titles = vs.get_paper_titles()
    if req.filename not in titles:
        raise HTTPException(status_code=404, detail=f"Paper '{req.filename}' is not indexed.")
    try:
        result = summarizer.summarize(req.filename, title=titles[req.filename])
    except RuntimeError as e:
        raise HTTPException(status_code=502, detail=str(e))
    return SummaryResponse(
        filename=result.filename, title=result.title,
        summary=result.full_summary, sources=result.sources,
    )
