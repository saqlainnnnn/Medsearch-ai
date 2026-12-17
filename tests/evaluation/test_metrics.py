import pytest

from app.evaluation.metrics import (
    citation_scores,
    mean_metrics,
    percentile,
    relevance_matrix,
    retrieval_metrics_at_k,
)
from app.schemas.document import Chunk
from app.schemas.evaluation import Evidence

DOC_ID = "00000000-0000-0000-0000-000000000001"

EV_A = Evidence(doc="Guide", page=3, text="metformin is the preferred initial pharmacologic agent")
EV_B = Evidence(doc="Guide", page=9, text="annual dilated eye examinations are recommended for adults")


def chunk(text: str, doc: str = "Guide", i: int = 0) -> Chunk:
    return Chunk(document_id=DOC_ID, chunk_index=i, content=text, source_title=doc)


A = chunk("Overall, metformin is the preferred initial pharmacologic agent for type 2 diabetes.")
B = chunk("Annual dilated eye examinations are recommended for adults with diabetes.")
X = chunk("Physical activity improves insulin sensitivity.")


def test_relevance_matrix() -> None:
    assert relevance_matrix([A, X, B], [EV_A, EV_B]) == [{0}, set(), {1}]


def test_perfect_ranking() -> None:
    m = retrieval_metrics_at_k([{0}, {1}, set()], n_evidence=2, k=2)

    assert (m.recall_at_k, m.precision_at_k, m.mrr, m.hit_rate, m.ndcg) == (1.0, 1.0, 1.0, 1.0, 1.0)


def test_relevant_at_rank_three() -> None:
    m = retrieval_metrics_at_k([set(), set(), {0}], n_evidence=1, k=5)

    assert m.recall_at_k == 1.0
    assert m.precision_at_k == pytest.approx(1 / 5)
    assert m.mrr == pytest.approx(1 / 3)
    assert m.ndcg == pytest.approx(0.5)  # 1/log2(4) over ideal 1


def test_cutoff_excludes_later_hits() -> None:
    m = retrieval_metrics_at_k([set(), set(), {0}], n_evidence=1, k=2)

    assert (m.recall_at_k, m.mrr, m.hit_rate, m.ndcg) == (0.0, 0.0, 0.0, 0.0)


def test_partial_recall_for_multi_evidence() -> None:
    m = retrieval_metrics_at_k([{0}, set()], n_evidence=2, k=2)

    assert m.recall_at_k == 0.5
    assert m.hit_rate == 1.0


def test_duplicate_chunks_do_not_inflate_ndcg() -> None:
    # Two overlapping chunks both match quote 0; only the first gains.
    m = retrieval_metrics_at_k([{0}, {0}, {1}], n_evidence=2, k=3)
    ideal = 1 + 1 / 1.584962500721156

    assert m.ndcg == pytest.approx((1 + 1 / 2) / ideal)
    assert m.precision_at_k == 1.0  # both positions do hold relevant text


def test_requires_evidence_and_positive_k() -> None:
    with pytest.raises(ValueError):
        retrieval_metrics_at_k([], n_evidence=0, k=5)
    with pytest.raises(ValueError):
        retrieval_metrics_at_k([], n_evidence=1, k=0)


def test_mean_metrics() -> None:
    a = retrieval_metrics_at_k([{0}], 1, 1)
    b = retrieval_metrics_at_k([set()], 1, 1)

    mean = mean_metrics([a, b])

    assert mean.recall_at_k == 0.5
    assert mean_metrics([]) is None


def test_citation_scores() -> None:
    precision, recall = citation_scores([A, X], [EV_A, EV_B])

    assert precision == 0.5
    assert recall == 0.5


def test_citation_scores_without_citations_or_evidence() -> None:
    assert citation_scores([], [EV_A]) == (None, 0.0)
    assert citation_scores([A], []) == (None, None)


def test_percentile() -> None:
    values = [10, 20, 30, 40, 50]

    assert percentile(values, 50) == 30
    assert percentile(values, 95) == pytest.approx(48)
    assert percentile([7], 95) == 7
    assert percentile([], 50) is None
