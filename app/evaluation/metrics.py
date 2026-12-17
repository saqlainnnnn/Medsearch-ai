"""
Retrieval and citation metrics over evidence-labelled examples.

Definitions, for a ranked chunk list R and n evidence quotes:

- rel(i): the evidence quotes chunk R[i] matches (see app.evaluation.text).
- recall@k: share of evidence quotes matched by some chunk in R[:k].
- precision@k: share of the k positions holding a matching chunk.
- hit@k: 1 if any chunk in R[:k] matches, else 0.
- MRR@k: 1 / rank of the first matching chunk within R[:k], else 0.
- nDCG@k: binary gains, where a chunk scores 1 only if it matches a quote
  no earlier chunk matched (so near-duplicate chunks don't inflate the
  score); the ideal DCG has min(n, k) hits at the top.

Unanswerable questions have no evidence and are left out of retrieval
metrics.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable, Sequence

from app.evaluation.text import MATCH_THRESHOLD, matches_evidence
from app.schemas.document import Chunk
from app.schemas.evaluation import Evidence, RetrievalMetrics


def relevance_matrix(
    chunks: Sequence[Chunk],
    evidence: Sequence[Evidence],
    threshold: float = MATCH_THRESHOLD,
) -> list[set[int]]:
    """
    For each chunk, the indices of the evidence quotes it matches.
    """
    return [
        {
            j
            for j, ev in enumerate(evidence)
            if matches_evidence(chunk.content, chunk.source_title, ev.doc, ev.text, threshold)
        }
        for chunk in chunks
    ]


def retrieval_metrics_at_k(
    rel: Sequence[set[int]],
    n_evidence: int,
    k: int,
) -> RetrievalMetrics:
    """
    Metrics for one ranked list, given its relevance matrix.
    """
    if n_evidence <= 0:
        raise ValueError("Retrieval metrics need at least one evidence quote.")
    if k <= 0:
        raise ValueError("k must be positive.")

    top = list(rel[:k])

    covered: set[int] = set()
    dcg = 0.0
    first_hit: int | None = None
    relevant_positions = 0

    for position, matched in enumerate(top):
        if matched:
            relevant_positions += 1
            if first_hit is None:
                first_hit = position + 1
        new = matched - covered
        if new:
            dcg += 1.0 / math.log2(position + 2)
            covered |= new

    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(n_evidence, k)))

    return RetrievalMetrics(
        recall_at_k=len(covered) / n_evidence,
        precision_at_k=relevant_positions / k,
        mrr=0.0 if first_hit is None else 1.0 / first_hit,
        hit_rate=1.0 if covered else 0.0,
        ndcg=dcg / ideal if ideal else 0.0,
    )


def mean_metrics(items: Iterable[RetrievalMetrics]) -> RetrievalMetrics | None:
    items = list(items)
    if not items:
        return None
    return RetrievalMetrics(
        recall_at_k=statistics.fmean(m.recall_at_k for m in items),
        precision_at_k=statistics.fmean(m.precision_at_k for m in items),
        mrr=statistics.fmean(m.mrr for m in items),
        hit_rate=statistics.fmean(m.hit_rate for m in items),
        ndcg=statistics.fmean(m.ndcg for m in items),
    )


def citation_scores(
    cited_chunks: Sequence[Chunk],
    evidence: Sequence[Evidence],
    threshold: float = MATCH_THRESHOLD,
) -> tuple[float | None, float | None]:
    """
    (precision, recall) of the chunks an answer cited, against evidence.

    precision: share of cited chunks that contain some evidence quote.
    recall: share of evidence quotes found in some cited chunk.
    Precision is None when nothing was cited; both are None when there
    is no evidence (unanswerable questions).

    This undercounts when an answer cites a chunk that supports the
    claim but is not the labelled passage (the same fact stated
    elsewhere). Judge-based faithfulness covers that case.
    """
    if not evidence:
        return None, None

    rel = relevance_matrix(cited_chunks, evidence, threshold)
    covered = set().union(*rel) if rel else set()

    precision = (
        sum(1 for matched in rel if matched) / len(rel) if rel else None
    )
    recall = len(covered) / len(evidence)

    return precision, recall


def percentile(values: Sequence[float], q: float) -> float | None:
    """
    Linear-interpolated percentile (q in [0, 100]); None for no values.
    """
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * q / 100
    low = math.floor(rank)
    high = math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def agreement(a: Sequence[bool], b: Sequence[bool]) -> tuple[float | None, float | None]:
    """
    (raw agreement, Cohen's kappa) between two binary labelings.

    Kappa corrects for chance agreement, which matters when one label
    dominates (most claims are supported, so a judge that always says
    "supported" would agree often by luck). Kappa is None when it is
    undefined (both raters used a single identical label throughout).
    """
    if len(a) != len(b):
        raise ValueError("Labelings must have the same length.")
    n = len(a)
    if n == 0:
        return None, None

    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa = sum(a) / n
    pb = sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if expected == 1.0:
        return observed, None
    return observed, (observed - expected) / (1 - expected)
