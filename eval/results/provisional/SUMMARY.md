Recall@5 (n = 124 answerable candidates)

| Variant | Chunks | bm25 | dense | hybrid | hybrid_rerank | hybrid_rerank_parent |
|---|---:|---:|---:|---:|---:|---:|
| Phase 1 code (baseline) | 508 | 0.585 | 0.714 | 0.669 | 0.722 | – |
| A · plain text, fixed windows | 508 | 0.585 | 0.714 | 0.669 | 0.722 | – |
| B · layout-aware, fixed windows | 491 | 0.589 | 0.694 | 0.681 | 0.710 | – |
| C · section-aware, no headers | 401 | 0.552 | 0.690 | 0.685 | 0.694 | 0.750 |
| D · section-aware + headers | 401 | 0.556 | 0.714 | 0.734 | 0.690 | 0.738 |
| E · D + new BM25 tokenizer | 401 | 0.657 | 0.714 | 0.730 | 0.698 | 0.750 |


| Variant | Config | R@5 | MRR@5 | nDCG@5 | R@10 | Tokens@5 | p50 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| Phase 1 code (baseline) | bm25 | 0.585 | 0.491 | 0.456 | 0.633 | nan | 26 |
| Phase 1 code (baseline) | dense | 0.714 | 0.563 | 0.525 | 0.823 | nan | 23 |
| Phase 1 code (baseline) | hybrid | 0.669 | 0.566 | 0.523 | 0.794 | nan | 26 |
| Phase 1 code (baseline) | hybrid_rerank | 0.722 | 0.588 | 0.550 | 0.831 | nan | 1204 |
| A · plain text, fixed windows | bm25 | 0.585 | 0.491 | 0.456 | 0.633 | 1152 | 29 |
| A · plain text, fixed windows | dense | 0.714 | 0.563 | 0.525 | 0.823 | 1073 | 24 |
| A · plain text, fixed windows | hybrid | 0.669 | 0.566 | 0.523 | 0.794 | 1112 | 25 |
| A · plain text, fixed windows | hybrid_rerank | 0.722 | 0.588 | 0.550 | 0.831 | 1108 | 1231 |
| B · layout-aware, fixed windows | bm25 | 0.589 | 0.518 | 0.474 | 0.637 | 1096 | 31 |
| B · layout-aware, fixed windows | dense | 0.694 | 0.566 | 0.523 | 0.762 | 1085 | 26 |
| B · layout-aware, fixed windows | hybrid | 0.681 | 0.580 | 0.530 | 0.810 | 1087 | 28 |
| B · layout-aware, fixed windows | hybrid_rerank | 0.710 | 0.633 | 0.573 | 0.770 | 1076 | 1546 |
| C · section-aware, no headers | bm25 | 0.552 | 0.499 | 0.452 | 0.637 | 1048 | 27 |
| C · section-aware, no headers | dense | 0.690 | 0.538 | 0.506 | 0.798 | 992 | 30 |
| C · section-aware, no headers | hybrid | 0.685 | 0.589 | 0.533 | 0.770 | 1027 | 32 |
| C · section-aware, no headers | hybrid_rerank | 0.694 | 0.637 | 0.565 | 0.738 | 1013 | 1391 |
| C · section-aware, no headers | hybrid_rerank_parent | 0.750 | 0.683 | 0.611 | 0.839 | 3110 | 1828 |
| D · section-aware + headers | bm25 | 0.556 | 0.490 | 0.445 | 0.649 | 1056 | 31 |
| D · section-aware + headers | dense | 0.714 | 0.592 | 0.549 | 0.823 | 995 | 27 |
| D · section-aware + headers | hybrid | 0.734 | 0.618 | 0.568 | 0.815 | 1034 | 32 |
| D · section-aware + headers | hybrid_rerank | 0.690 | 0.638 | 0.565 | 0.770 | 1021 | 1452 |
| D · section-aware + headers | hybrid_rerank_parent | 0.738 | 0.679 | 0.605 | 0.863 | 3141 | 1532 |
| E · D + new BM25 tokenizer | bm25 | 0.657 | 0.566 | 0.521 | 0.766 | 1042 | 33 |
| E · D + new BM25 tokenizer | dense | 0.714 | 0.592 | 0.549 | 0.823 | 995 | 36 |
| E · D + new BM25 tokenizer | hybrid | 0.730 | 0.616 | 0.571 | 0.851 | 1029 | 43 |
| E · D + new BM25 tokenizer | hybrid_rerank | 0.698 | 0.643 | 0.571 | 0.758 | 1009 | 2398 |
| E · D + new BM25 tokenizer | hybrid_rerank_parent | 0.750 | 0.685 | 0.612 | 0.851 | 3099 | 1777 |


Paired bootstrap, recall@5 difference (candidate - baseline), 95% CI:

| Change | Baseline | Candidate | Δ R@5 | 95% CI |
|---|---|---|---:|---|
| layout-aware loading (fixed windows) | A hybrid_rerank | B hybrid_rerank | -0.012 | [-0.077, +0.052] |
| section chunks vs fixed windows (hybrid) | B hybrid | C hybrid | +0.004 | [-0.048, +0.056] |
| contextual headers (hybrid) | C hybrid | D hybrid | +0.048 | [+0.000, +0.097] |
| contextual headers (dense) | C dense | D dense | +0.024 | [-0.032, +0.081] |
| reranking on section chunks | D hybrid | D hybrid_rerank | -0.044 | [-0.101, +0.012] |
| parent-child vs rerank | D hybrid_rerank | D hybrid_rerank_parent | +0.048 ** | [+0.016, +0.085] |
| Phase 1 production vs D hybrid | P1 hybrid_rerank | D hybrid | +0.012 | [-0.065, +0.089] |
| new BM25 tokenizer (bm25) | D bm25 | E bm25 | +0.101 ** | [+0.032, +0.173] |
| new BM25 tokenizer (hybrid) | D hybrid | E hybrid | -0.004 | [-0.056, +0.048] |
| new BM25 tokenizer (hybrid_rerank) | D hybrid_rerank | E hybrid_rerank | +0.008 | [+0.000, +0.024] |

** = interval excludes 0.
