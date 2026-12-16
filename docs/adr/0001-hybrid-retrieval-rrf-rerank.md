# 0001. Hybrid retrieval with RRF, then cross-encoder reranking

- Status: Accepted
- Date: 2026-12-15

## Context

Medical questions mix two vocabularies.

- **Exact terms.** Drug names, "A1C", "eGFR < 45", guideline numbers. Lexical matching handles these well; small embedding models blur them.
- **Lay or paraphrased wording.** "Average blood sugar metric" for "A1C", "sent to a specialist" for "refer". Here dense retrieval wins.

The corpus is small (hundreds of chunks), so first-stage search costs almost nothing. Ranking quality in the top 5, which is what the LLM sees, is what matters.

## Decision

1. **Two first-stage retrievers**, run independently:
   - BM25 (`rank_bm25`) over chunk text plus its contextual header;
   - dense search with `BAAI/bge-small-en-v1.5`, normalised embeddings and FAISS `IndexFlatIP` (exact inner product).
2. **Reciprocal Rank Fusion** (k = 60) merges the two rankings into the top `TOP_K` = 30 candidates.
3. **A cross-encoder reranks** the 30 candidates (`RERANKER_MODEL`; the measured setup uses `cross-encoder/ms-marco-MiniLM-L6-v2`), and the top `FINAL_TOP_K` = 5 go to the LLM.

Each stage sits behind an interface (`BaseRetriever`, `BaseReranker`). The eval harness can therefore run `bm25`, `dense`, `hybrid` and `hybrid_rerank` on the same loaded index and attribute gains to each stage.

## Consequences

- RRF needs no score calibration. BM25 scores are unbounded and cosine scores sit in [-1, 1]; fusing ranks sidesteps normalising them.
- The cross-encoder is the most expensive stage on CPU: about 1.1 s for 30 pairs, as much as the LLM call. It is the first thing to move to a GPU, shrink, or cut back to fewer candidates.
- Flat FAISS is exact and fine below ~10^5 chunks. Beyond that, switch to IVF/HNSW and measure the recall loss.
- The first BM25 tokenizer was `lower().split()`, which kept punctuation attached ("diabetes," ≠ "diabetes"). It now normalises text, splits words and numbers, drops function words and stems (`app/retrieval/sparse/tokenizer.py`). BM25 recall@5 went from 0.556 to 0.665. With the weak tokenizer, fusing BM25 into dense search lowered recall, so the fusion is only as good as its weakest input.
- Measured caveat (provisional set): on section-aware chunks, reranking did not improve recall@5 over hybrid (−0.044, 95% CI [−0.101, +0.012]); it slightly improved MRR. The cross-encoder scores the chunk text without the contextual header that BM25 and dense search see, and it is trained on web search (MS MARCO). Two cheap experiments follow: rerank on `index_text`, and try a biomedical or larger reranker. The stage stays, because its value depends on the reranker and the evaluation is not final.

## Alternatives considered

- **Dense only.** Simpler, but loses on exact terms. In the pilot, dense recall@5 was 0.55 against 0.75 for BM25.
- **Weighted score fusion** (α·dense + (1−α)·bm25). Needs per-corpus score normalisation and tuning α; RRF is parameter-light and robust.
- **LLM reranking.** Better on hard cases, but costs an LLM call per query against a free-tier quota of about 100 requests per day.
