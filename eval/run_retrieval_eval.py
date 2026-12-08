"""
Retrieval evaluation: dense vs BM25 vs hybrid, across chunk sizes.

    python eval/run_retrieval_eval.py            # downloads the two papers on first run

Writes eval/results.md and eval/results.json. No LLM or API key is needed:
this measures only whether the right page is retrieved, which is the part of
RAG that decides whether the model *can* answer correctly.

Metrics (over all questions):
  hit@k   share of questions where a relevant chunk is in the top k
  MRR@10  mean of 1/rank of the first relevant chunk (0 if not in the top 10)
"""

import json
import os
import re
import statistics
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "eval"
PAPERS_DIR = EVAL_DIR / "papers"

# Keep the evaluation index out of the app's real data directory.
os.environ["CHROMA_PERSIST_DIR"] = tempfile.mkdtemp(prefix="rag-eval-")
sys.path.insert(0, str(ROOT))

import fitz  # noqa: E402

from chunking import DocumentChunker  # noqa: E402
from config import config  # noqa: E402
from ingest import index_pdf  # noqa: E402
from vector_store import RETRIEVAL_MODES, VectorStoreManager  # noqa: E402

CHUNK_SIZES = [500, 1000, 1500]
TOP_K = 10


def load_questions():
    return json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))


def ensure_papers(papers):
    PAPERS_DIR.mkdir(exist_ok=True)
    for filename, url in papers.items():
        path = PAPERS_DIR / filename
        if not path.exists():
            print(f"Downloading {url} -> {path}")
            req = urllib.request.Request(url, headers={"User-Agent": "rag-eval"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                path.write_bytes(resp.read())


def page_texts(path):
    doc = fitz.open(str(path))
    texts = [re.sub(r"\s+", " ", doc[i].get_text("text")).lower() for i in range(doc.page_count)]
    doc.close()
    return texts


def relevant_pages(questions):
    """Label each question with the pages that contain one of its evidence phrases."""
    cache = {}
    for q in questions:
        texts = cache.setdefault(q["paper"], page_texts(PAPERS_DIR / q["paper"]))
        pages = {
            i + 1 for i, t in enumerate(texts)
            if any(ev.lower() in t for ev in q["evidence"])
        }
        if not pages:
            raise SystemExit(f"Evidence not found in {q['paper']}: {q['evidence']}")
        q["relevant_pages"] = sorted(pages)
    return questions


def first_relevant_rank(docs, q):
    for rank, d in enumerate(docs, start=1):
        if d.metadata.get("filename") == q["paper"] and d.metadata.get("page_number") in q["relevant_pages"]:
            return rank
    return None


def evaluate(vs, questions, mode, scoped=False):
    """scoped=True restricts each search to the question's paper, like the app's paper selector."""
    ranks, latencies = [], []
    for q in questions:
        start = time.perf_counter()
        filenames = [q["paper"]] if scoped else None
        docs = vs.search(q["question"], k=TOP_K, mode=mode, filenames=filenames)
        latencies.append((time.perf_counter() - start) * 1000)
        ranks.append(first_relevant_rank(docs, q))
    n = len(questions)
    hit = lambda k: sum(1 for r in ranks if r is not None and r <= k) / n  # noqa: E731
    return {
        "hit@1": hit(1), "hit@3": hit(3), "hit@5": hit(5), "hit@10": hit(10),
        "mrr@10": sum(1 / r for r in ranks if r) / n,
        "median_latency_ms": statistics.median(latencies),
        "misses_at_5": [q["question"] for q, r in zip(questions, ranks) if r is None or r > 5],
    }


def main():
    data = load_questions()
    ensure_papers(data["papers"])
    questions = relevant_pages(data["questions"])

    results = []
    for size in CHUNK_SIZES:
        config.CHROMA_COLLECTION_NAME = f"eval_chunks_{size}"
        vs = VectorStoreManager()
        chunker = DocumentChunker(chunk_size=size, chunk_overlap=size // 5)
        total = 0
        for filename in data["papers"]:
            total += index_pdf(str(PAPERS_DIR / filename), filename, vs, chunker=chunker).chunks
        vs.bm25_index()  # build once so latency measures querying, not indexing
        for scoped in (False, True):
            for mode in RETRIEVAL_MODES:
                m = evaluate(vs, questions, mode, scoped=scoped)
                m.update({"chunk_size": size, "chunks": total, "mode": mode,
                          "scope": "paper" if scoped else "all"})
                results.append(m)
                print(f"scope={m['scope']:<5} chunk={size:<5} mode={mode:<6} hit@1={m['hit@1']:.2f} "
                      f"hit@5={m['hit@5']:.2f} mrr={m['mrr@10']:.3f} latency={m['median_latency_ms']:.0f}ms")

    write_report(results, questions)


def write_report(results, questions):
    (EVAL_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = [
        "# Retrieval evaluation results",
        "",
        "- **Corpus:** 2 papers (*Attention Is All You Need*, *BERT*) indexed together.",
        f"- **Questions:** {len(questions)} paraphrased questions. Relevant pages come from evidence phrases (see `questions.json`).",
        f"- **Embedding model:** `{config.EMBEDDING_MODEL}`. Chunk overlap = 20% of chunk size. Latency is the median per query on CPU.",
        "- **Scopes:** *all papers* means retrieval must also find the right paper. *Selected paper* restricts the search to the question's paper, like the app's paper selector.",
        "- **Reproduce:** `python eval/run_retrieval_eval.py`",
    ]
    for scope, title in (("all", "Search across all papers"), ("paper", "Search scoped to the selected paper")):
        rows = [r for r in results if r["scope"] == scope]
        best = max(rows, key=lambda r: (r["mrr@10"], r["hit@5"]))
        lines += [
            "", f"## {title}", "",
            "| Chunk size | Mode | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 | Latency (ms) |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in rows:
            mark = " **(best)**" if r is best else ""
            lines.append(
                f"| {r['chunk_size']} | {r['mode']}{mark} | {r['hit@1']:.2f} | {r['hit@3']:.2f} | "
                f"{r['hit@5']:.2f} | {r['hit@10']:.2f} | {r['mrr@10']:.3f} | {r['median_latency_ms']:.0f} |"
            )
        lines += ["", f"Misses at k=5 for the best configuration ({best['mode']}, chunk {best['chunk_size']}):", ""]
        lines += [f"- {q}" for q in best["misses_at_5"]] or ["- none"]
    (EVAL_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {EVAL_DIR / 'results.md'}")


if __name__ == "__main__":
    main()
