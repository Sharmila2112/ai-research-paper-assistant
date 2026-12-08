# AI Research Paper Assistant

**Ask questions about research papers and get answers grounded in the PDFs, with page-level citations.**

A Retrieval-Augmented Generation (RAG) application built with LangChain, ChromaDB, BGE embeddings and Google Gemini. Upload one or more papers. The app indexes them locally and can answer questions, write structured summaries, explain the methodology in plain language, compare papers side by side, and draft a literature review. Every answer cites its sources.

It ships as a **Streamlit UI** and a **FastAPI REST API**, runs with **one Docker command**, and its retrieval quality is **measured**: hybrid BM25 + dense search is benchmarked against dense-only on a labelled question set (see [Evaluation](#evaluation)).

> **Measured result:** on a 38-question benchmark over two papers, tuning chunk size and adding hybrid search raised **top-1 retrieval accuracy from 63% to 71%** and **MRR from 0.703 to 0.765** compared with the original dense-only setup ([details](#evaluation)).

![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white)

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?logo=langchain&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FF6F00)
![Gemini](https://img.shields.io/badge/Google%20Gemini-LLM-8E75B2?logo=googlegemini&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
[![tests](https://github.com/Sharmila2112/ai-research-paper-assistant/actions/workflows/tests.yml/badge.svg)](https://github.com/Sharmila2112/ai-research-paper-assistant/actions/workflows/tests.yml)

---

## The problem

Reading and comparing research papers is slow. General-purpose chatbots summarise papers they haven't read, invent details, and rarely say where a claim comes from. A researcher or student needs answers that are **traceable to a specific page of a specific paper**.

## The solution

The assistant retrieves the most relevant passages from your own PDFs and tells the LLM to answer **only from those passages**, citing paper title and page number. If the answer isn't in the papers, the model is told to say so rather than guess.

## Features

| Feature | What it does |
|---|---|
| **Q&A with citations** | Ask anything. The answer is streamed and listed with paper and page sources. You can limit the search to selected papers. |
| **Structured summary** | 8 sections: Research Problem, Objective, Methodology, Dataset, Experiments, Results, Limitations, Future Work. |
| **Methodology explainer** | A beginner-friendly, step-by-step explanation, with an optional custom question. |
| **Paper comparison** | A markdown table comparing 2+ papers on problem, method, dataset, results, advantages and limitations. |
| **Literature review** | A formal, synthesised review across multiple papers. |
| **Paper management** | Upload several PDFs at once, see what's indexed, and delete a paper with all its chunks. |

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF upload] --> B[PyMuPDF<br/>page text + metadata]
        B --> C[RecursiveCharacterTextSplitter<br/>500 chars, 100 overlap]
        C --> D[BGE-small-en-v1.5<br/>normalised embeddings]
        D --> E[(ChromaDB<br/>persistent collection)]
    end
    subgraph Query
        Q[User question<br/>Streamlit UI or REST API] --> R[BGE query embedding<br/>+ instruction prefix]
        Q --> BM[BM25 keyword search]
        R --> S[Dense top-k<br/>optional per-paper filter]
        E --> S
        E -. chunk texts .-> BM
        S --> F[Reciprocal Rank Fusion]
        BM --> F
        F --> T[Numbered context<br/>title + page labels]
        T --> U[Gemini<br/>grounded prompt]
        U --> V[Streamed answer<br/>+ deduplicated citations]
    end
```

Summary, comparison, methodology and literature-review modes use **multi-query retrieval**. They run several focused queries (for example "dataset benchmark evaluation data" and "limitations weaknesses"), merge the results, and remove duplicate chunks by ID. This gives the LLM coverage of the whole paper, not only one region of it.

## Tech stack

| Layer | Technology |
|---|---|
| UI | Streamlit |
| API | FastAPI (OpenAPI docs at `/docs`) |
| Retrieval | Dense (BGE + ChromaDB), BM25 (`rank-bm25`), hybrid via Reciprocal Rank Fusion |
| Packaging | Docker, docker-compose (CPU-only PyTorch, embedding model baked in) |
| Orchestration | LangChain (`langchain-core`, `langchain-google-genai`, `langchain-chroma`) |
| LLM | Google Gemini (`gemini-2.0-flash` by default, configurable) |
| Embeddings | `BAAI/bge-small-en-v1.5` via `sentence-transformers`, run locally |
| Vector store | ChromaDB (persistent, on disk) |
| PDF parsing | PyMuPDF |
| Testing | pytest + GitHub Actions |

## Project structure

```text
├── app.py                    # Streamlit UI: sidebar upload + 5 feature tabs
├── api.py                    # FastAPI REST API: upload, search, ask, summary
├── ingest.py                 # Shared ingestion path (UI, API, evaluation)
├── hybrid_retrieval.py       # BM25 index + Reciprocal Rank Fusion
├── eval/                     # Labelled question set + retrieval benchmark
├── Dockerfile, docker-compose.yml
├── config.py                 # Env / st.secrets configuration
├── pdf_processor.py          # PDF → cleaned page text + metadata, title detection
├── chunking.py               # Page → overlapping chunks with deterministic chunk IDs
├── embeddings.py             # LangChain Embeddings wrapper for BGE (query prefix)
├── vector_store.py           # ChromaDB manager: upsert, list, delete, filtered search
├── retriever.py              # Retrieval → numbered context + citations
├── rag_chain.py              # Grounded Q&A (invoke + streaming)
├── summarizer.py             # 8-section structured summary
├── methodology_explainer.py  # Beginner-friendly methodology explanation
├── comparison_engine.py      # Multi-paper comparison table
├── literature_review.py      # Multi-paper literature review
├── utils.py                  # Upload handling and Streamlit helpers
└── tests/                    # pytest suite (no API key or model download needed)
```

## Getting started

### Quick start with Docker

```bash
git clone https://github.com/Sharmila2112/ai-research-paper-assistant.git
cd ai-research-paper-assistant
echo GOOGLE_API_KEY=your-key > .env     # optional: /search works without it
docker compose up --build
```

UI: http://localhost:8501 · API docs: http://localhost:8000/docs

### Prerequisites (local setup)

- Python 3.10+ (developed on 3.11)
- A Google Gemini API key ([Google AI Studio](https://aistudio.google.com/apikey))

### Installation

```bash
git clone https://github.com/Sharmila2112/ai-research-paper-assistant.git
cd ai-research-paper-assistant
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads the BGE embedding model (about 130 MB) from Hugging Face.

### Configuration

```bash
cp .env.example .env               # then set GOOGLE_API_KEY
```

| Variable | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | (required) | Gemini API key. `st.secrets` is also supported. |
| `GEMINI_MODEL` | `gemini-2.0-flash` | Generation model |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-transformers model |
| `CHROMA_PERSIST_DIR` | `./data/chroma_db` | Where the index is stored |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `500` / `100` | Chunking parameters in characters (chosen from the evaluation) |
| `TOP_K_RESULTS` | `8` | Chunks retrieved per Q&A query |
| `RETRIEVAL_MODE` | `hybrid` | `dense`, `bm25` or `hybrid` (chosen from the evaluation) |
| `TEMPERATURE` / `MAX_OUTPUT_TOKENS` | `0.2` / `2048` | Generation settings |

### Run

```bash
streamlit run app.py
```

Open http://localhost:8501, upload PDFs in the sidebar, click **Process & Index PDFs**, then use the tabs.

Or run the REST API:

```bash
uvicorn api:app --reload               # interactive docs: http://localhost:8000/docs
```

## REST API

| Method | Endpoint | Purpose | Needs LLM key |
|---|---|---|---|
| GET | `/health` | Liveness, and whether an LLM key is configured | No |
| GET | `/papers` | List indexed papers | No |
| POST | `/papers` | Upload one or more PDFs (multipart). Checks extension, PDF signature, 25 MB limit, and strips any client-supplied path. Partial success is reported per file. | No |
| DELETE | `/papers/{filename}` | Remove a paper and all its chunks | No |
| POST | `/search` | Retrieval only: top-k chunks with paper and page (`mode`: dense, bm25, hybrid) | No |
| POST | `/ask` | Grounded answer + citations | Yes |
| POST | `/summary` | 8-section structured summary of one paper | Yes |

```bash
curl -F "files=@attention.pdf" localhost:8000/papers
curl -X POST localhost:8000/search -H "Content-Type: application/json" \
     -d '{"query": "What hardware was the model trained on?", "k": 3}'
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Which regularisation techniques are used?"}'
```

Missing LLM key → `503`, LLM failure → `502`, unknown paper → `404`, invalid input → `422`.

### Run the tests

```bash
pip install -r requirements-test.txt
pytest -q
```

The tests cover PDF extraction, chunking and ID stability, context formatting, citation de-duplication, multi-query merging, BM25 and rank fusion, and every REST endpoint (including upload validation and error codes). Fakes replace the vector store and the LLM, so they need no API key, no GPU and no model download. CI also builds the Docker image and smoke-tests the API inside the container.

## Evaluation

A RAG answer can only be as good as the passages it retrieves, so retrieval is measured directly rather than judged by eye.

**Setup**
- *Attention Is All You Need* and *BERT* are indexed together.
- [38 paraphrased questions](eval/questions.json).
- A retrieved chunk counts as correct if it comes from the right paper **and** a page containing the question's evidence phrase. Pages are found automatically, not hand-picked.
- Metrics: **hit@k** (the right page is in the top k) and **MRR@10** (how high the first correct chunk ranks).

**Search across all papers** (the app's default):

| Configuration | hit@1 | hit@5 | hit@10 | MRR@10 |
|---|---|---|---|---|
| Dense, 1000-char chunks *(original)* | 0.63 | 0.84 | 0.87 | 0.703 |
| Dense, 500-char chunks | 0.63 | 0.87 | 0.89 | 0.718 |
| BM25 only, 500-char chunks | 0.53 | 0.89 | 0.89 | 0.664 |
| **Hybrid (dense + BM25, RRF), 500-char chunks** *(new default)* | **0.71** | 0.84 | **0.92** | **0.765** |

**What the numbers show**
- **Smaller chunks help dense retrieval.** MRR falls as chunks grow: 0.718 at 500, 0.703 at 1000, 0.667 at 1500. Long chunks dilute the embedding.
- **Hybrid mainly improves ranking.** It puts the right page first more often (hit@1 +8 points), while top-5 recall stays about the same.
- **Scoped search is a different story.** When the search is restricted to one paper, dense-only with 500-char chunks scores highest (MRR 0.800), and hybrid is close behind (0.786). Hybrid was chosen as the default because it's best in the default all-papers mode and nearly best when scoped.
- **Remaining misses.** Questions that don't name their paper ("which activation function does *the model* use?") are a common failure when both papers are searched. In the best configuration, scoping the search to the right paper cuts misses in the top 5 from 6 to 3. The rest (for example the GLUE score, which is mainly reported in a table) are candidates for a re-ranker.
- **Latency.** Hybrid adds no meaningful cost: about 50 ms per query on CPU, nearly all of it embedding.

**Caveats.** 38 questions is a small set (one question = 2.6 points), so small differences are within noise. Full tables for all 18 configurations are in [`eval/results.md`](eval/results.md). To reproduce: `python eval/run_retrieval_eval.py`.

## Example

**Question** (with *Attention Is All You Need* indexed): *What regularisation techniques are used during training?*

**Answer format:** a streamed answer that refers to the retrieved passages, followed by citations in this form:

```text
📎 Citations
1. "Attention Is All You Need" — Page 7 [attention.pdf]
2. "Attention Is All You Need" — Page 8 [attention.pdf]
```

The answer text depends on the model and on your PDF.

## Implementation details and design decisions

- **BGE query instruction.** BGE models retrieve better when *queries* (not documents) start with `"Represent this sentence for searching relevant passages: "`. The custom `BGEEmbeddings` class applies the prefix only in `embed_query`, and L2-normalises vectors so cosine similarity behaves correctly.
- **Hybrid retrieval with Reciprocal Rank Fusion.** Embeddings capture meaning but can miss exact tokens like `dff = 2048` or `SQuAD v2.0`, which BM25 matches directly. RRF merges the two ranked lists by rank, so the very different score scales never need calibrating. The BM25 index is built from the chunks already in ChromaDB and cached until the next upload or delete.
- **Configuration chosen by measurement.** Chunk size, retrieval mode and top-k defaults come from the evaluation above, not from guesswork.
- **Deterministic chunk IDs** (`<file>__page<N>__chunk<M>`) make indexing idempotent. When a paper is re-uploaded, its old chunks are deleted before the new ones are added, so a shorter revision never leaves stale chunks behind.
- **Title detection by typography.** The title is the largest horizontal text on page 1 that's clearly bigger than the body font. This ignores licence notices above the title and the rotated arXiv identifier in the margin, both of which a "first line" heuristic picks up by mistake.
- **Page-level metadata survives chunking**, so every retrieved chunk can be cited by title and page.
- **Metadata filtering** (`filename` / `$in`) limits retrieval to selected papers without separate collections.
- **Grounding prompt.** The model is told to use only the provided context, cite pages, and say when information is missing. The summary prompt asks for "Not explicitly mentioned" rather than invented content.
- **Lazy singletons** for the embedding model, vector store and LLM clients avoid reloading on each Streamlit rerun. Heavy imports are skipped entirely when no API key is configured.
- **Error handling.** Scanned or empty PDFs raise a clear error. Multi-file uploads report per-file failures without stopping the batch, and LLM errors appear in the UI.

## Limitations

- Text-based PDFs only. Scanned PDFs need OCR, which isn't implemented.
- Tables, figures and equations come through as plain text, so layout is lost.
- Citations are page-level, and their quality depends on the LLM following the prompt.

## Roadmap

- [x] Hybrid retrieval (BM25 + dense, Reciprocal Rank Fusion)
- [x] FastAPI backend
- [x] Retrieval evaluation set (hit rate / MRR) across chunk sizes
- [x] Docker + docker-compose, built and smoke-tested in CI
- [ ] Cross-encoder re-ranker, benchmarked with the same evaluation set
- [ ] Answer-level evaluation (faithfulness of generated answers to retrieved context)
- [ ] OCR fallback for scanned papers

## Contributing

Issues and pull requests are welcome. Please run `pytest` before you open a PR.

## Author

**Sharmila Abdulrazak**, AI/ML Engineer
[Portfolio](https://portfolio-blush-one-fekkbazkqg.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/sharmila-a-abdul-razak) · [GitHub](https://github.com/Sharmila2112)
