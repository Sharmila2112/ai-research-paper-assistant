"""Tests for BM25 keyword search and Reciprocal Rank Fusion."""

from langchain_core.documents import Document

from hybrid_retrieval import BM25Index, hybrid_search, reciprocal_rank_fusion, tokenize


def _doc(cid, text, filename="a.pdf"):
    return Document(page_content=text, metadata={"chunk_id": cid, "filename": filename})


CORPUS = [
    _doc("c1", "The feed-forward layer has inner dimension dff = 2048 and dmodel = 512."),
    _doc("c2", "We trained on 8 NVIDIA P100 GPUs for 12 hours."),
    _doc("c3", "BERT obtains 93.2 F1 on SQuAD v1.1.", filename="bert.pdf"),
    _doc("c4", "Attention weights are computed with a softmax over scaled dot products."),
]


def test_tokenize_keeps_numbers_and_versions_and_drops_stop_words():
    assert tokenize("What is the F1 on SQuAD v1.1 with 2,048 dims?") == [
        "f1", "squad", "v1.1", "2", "048", "dims",
    ]


def test_bm25_finds_exact_numbers():
    hits = BM25Index(CORPUS).search("dff 2048", k=2)
    assert hits[0].metadata["chunk_id"] == "c1"


def test_bm25_respects_paper_filter_and_skips_zero_scores():
    index = BM25Index(CORPUS)
    assert [d.metadata["chunk_id"] for d in index.search("SQuAD F1", k=5, filenames=["bert.pdf"])] == ["c3"]
    assert index.search("SQuAD F1", k=5, filenames=["a.pdf"]) == []
    assert index.search("zebra", k=5) == []


def test_bm25_on_empty_corpus():
    assert BM25Index([]).search("anything", k=3) == []


def test_rrf_rewards_documents_ranked_well_by_both_lists():
    a, b, c, d = (_doc(x, x) for x in "abcd")
    fused = reciprocal_rank_fusion([[a, b, c], [b, d, a]], k=4)
    # b is 2nd + 1st, a is 1st + 3rd -> b first; c and d appear only once.
    assert [doc.metadata["chunk_id"] for doc in fused] == ["b", "a", "d", "c"]


def test_rrf_truncates_to_k_and_deduplicates():
    a, b = _doc("a", "a"), _doc("b", "b")
    fused = reciprocal_rank_fusion([[a, b], [a, b]], k=1)
    assert [doc.metadata["chunk_id"] for doc in fused] == ["a"]


def test_hybrid_rescues_keyword_match_missed_by_dense():
    dense = [CORPUS[3], CORPUS[1]]               # semantic results miss the numeric chunk
    fused = hybrid_search(dense, BM25Index(CORPUS), "dff 2048", k=3)
    assert "c1" in [d.metadata["chunk_id"] for d in fused]
