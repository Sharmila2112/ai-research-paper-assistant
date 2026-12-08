# Retrieval evaluation results

- **Corpus:** 2 papers (*Attention Is All You Need*, *BERT*) indexed together.
- **Questions:** 38 paraphrased questions. Relevant pages come from evidence phrases (see `questions.json`).
- **Embedding model:** `BAAI/bge-small-en-v1.5`. Chunk overlap = 20% of chunk size. Latency is the median per query on CPU.
- **Scopes:** *all papers* means retrieval must also find the right paper. *Selected paper* restricts the search to the question's paper, like the app's paper selector.
- **Reproduce:** `python eval/run_retrieval_eval.py`

## Search across all papers

| Chunk size | Mode | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 | Latency (ms) |
|---|---|---|---|---|---|---|---|
| 500 | dense | 0.63 | 0.76 | 0.87 | 0.89 | 0.718 | 53 |
| 500 | bm25 | 0.53 | 0.79 | 0.89 | 0.89 | 0.664 | 1 |
| 500 | hybrid **(best)** | 0.71 | 0.76 | 0.84 | 0.92 | 0.765 | 48 |
| 1000 | dense | 0.63 | 0.71 | 0.84 | 0.87 | 0.703 | 45 |
| 1000 | bm25 | 0.63 | 0.82 | 0.84 | 0.92 | 0.722 | 0 |
| 1000 | hybrid | 0.63 | 0.79 | 0.84 | 0.89 | 0.728 | 47 |
| 1500 | dense | 0.58 | 0.74 | 0.76 | 0.82 | 0.667 | 59 |
| 1500 | bm25 | 0.61 | 0.79 | 0.82 | 0.92 | 0.710 | 0 |
| 1500 | hybrid | 0.61 | 0.74 | 0.79 | 0.89 | 0.683 | 63 |

Misses at k=5 for the best configuration (hybrid, chunk 500):

- What hardware was the Transformer trained on?
- What regularization techniques are applied during training?
- What overall GLUE score does the model reach?
- What compute hardware was used for pre-training?
- What happens to accuracy when the next sentence prediction objective is removed?
- Which activation function does the model use?

## Search scoped to the selected paper

| Chunk size | Mode | hit@1 | hit@3 | hit@5 | hit@10 | MRR@10 | Latency (ms) |
|---|---|---|---|---|---|---|---|
| 500 | dense **(best)** | 0.74 | 0.82 | 0.92 | 0.95 | 0.800 | 46 |
| 500 | bm25 | 0.55 | 0.84 | 0.95 | 0.97 | 0.707 | 1 |
| 500 | hybrid | 0.71 | 0.87 | 0.87 | 0.97 | 0.786 | 48 |
| 1000 | dense | 0.68 | 0.82 | 0.87 | 0.87 | 0.753 | 54 |
| 1000 | bm25 | 0.66 | 0.82 | 0.92 | 0.97 | 0.757 | 0 |
| 1000 | hybrid | 0.68 | 0.84 | 0.92 | 0.97 | 0.786 | 63 |
| 1500 | dense | 0.66 | 0.79 | 0.82 | 0.87 | 0.729 | 60 |
| 1500 | bm25 | 0.66 | 0.82 | 0.89 | 0.95 | 0.753 | 1 |
| 1500 | hybrid | 0.63 | 0.76 | 0.87 | 0.97 | 0.720 | 64 |

Misses at k=5 for the best configuration (dense, chunk 500):

- What hardware was the Transformer trained on?
- What overall GLUE score does the model reach?
- How large is the WordPiece vocabulary?
