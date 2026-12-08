"""
hybrid_retrieval.py
-------------------
Hybrid search = dense (embedding) search + sparse (BM25 keyword) search,
merged with Reciprocal Rank Fusion (RRF).

Why: dense embeddings capture meaning ("how long did training take?") but can
miss exact tokens such as numbers, model names and acronyms ("dff = 2048",
"SQuAD v2.0"). BM25 is strong on exactly those. RRF combines the two ranked
lists without having to calibrate their very different score scales.
"""

import re
from typing import Dict, Iterable, List, Optional, Sequence

from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

RETRIEVAL_MODES = ("dense", "bm25", "hybrid")

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")

# A small stop-word list keeps BM25 focused on content words.
_STOP_WORDS = frozenset(
    "a an and are as at be by does do for from how in is it of on or that the "
    "this to was were what when which who why with".split()
)


def tokenize(text: str) -> List[str]:
    """Lower-case word/number tokens; keeps tokens like '2.0', 'v1.1', 'bert-base'."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOP_WORDS]


def _doc_key(doc: Document) -> str:
    return doc.metadata.get("chunk_id") or doc.page_content[:200]


class BM25Index:
    """In-memory BM25 index over a fixed list of chunks."""

    def __init__(self, documents: Sequence[Document]):
        self.documents = list(documents)
        corpus = [tokenize(d.page_content) for d in self.documents]
        # BM25Okapi cannot be built on an empty corpus.
        self._bm25 = BM25Okapi(corpus) if any(corpus) else None

    def search(
        self, query: str, k: int, filenames: Optional[Iterable[str]] = None
    ) -> List[Document]:
        if self._bm25 is None:
            return []
        allowed = set(filenames) if filenames else None
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(self.documents)), key=lambda i: scores[i], reverse=True)
        results: List[Document] = []
        for i in ranked:
            if scores[i] <= 0:
                break
            doc = self.documents[i]
            if allowed is not None and doc.metadata.get("filename") not in allowed:
                continue
            results.append(doc)
            if len(results) == k:
                break
        return results


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[Document]], k: int, rrf_k: int = 60
) -> List[Document]:
    """Merge ranked lists: score(d) = sum over lists of 1 / (rrf_k + rank).

    rrf_k = 60 is the constant from the original RRF paper (Cormack et al., 2009);
    it damps the influence of any single list's top ranks.
    """
    scores: Dict[str, float] = {}
    docs: Dict[str, Document] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            key = _doc_key(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            docs.setdefault(key, doc)
    ordered = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [docs[key] for key in ordered[:k]]


def hybrid_search(
    dense_results: Sequence[Document],
    bm25_index: BM25Index,
    query: str,
    k: int,
    filenames: Optional[Iterable[str]] = None,
    candidate_k: int = 20,
) -> List[Document]:
    """Fuse pre-computed dense results with BM25 results for the same query."""
    sparse_results = bm25_index.search(query, k=candidate_k, filenames=filenames)
    return reciprocal_rank_fusion([dense_results, sparse_results], k=k)
