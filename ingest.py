"""
ingest.py
---------
One ingestion path shared by the Streamlit UI, the REST API and the evaluation
script: PDF -> pages -> chunks -> vector store.
"""

from dataclasses import dataclass

from chunking import DocumentChunker
from pdf_processor import PDFProcessor


@dataclass
class IngestResult:
    filename: str
    title: str
    pages: int
    chunks: int


def index_pdf(path: str, filename: str, vector_store, chunker: DocumentChunker = None) -> IngestResult:
    """Extract, chunk and (re-)index one PDF under `filename`.

    Any chunks from an earlier upload of the same filename are removed first,
    so re-indexing a revised paper never leaves stale chunks behind.

    Raises:
        ValueError / RuntimeError from PDFProcessor for unreadable or scanned PDFs.
    """
    pages = PDFProcessor().process_pdf(path)
    for page in pages:
        page.metadata["filename"] = filename
        page.metadata["source"] = filename   # don't store server temp paths

    chunks = (chunker or DocumentChunker()).chunk_pages(pages)
    vector_store.delete_paper(filename)
    added = vector_store.add_documents(chunks)
    return IngestResult(
        filename=filename,
        title=pages[0].metadata.get("title", filename),
        pages=len(pages),
        chunks=added,
    )
