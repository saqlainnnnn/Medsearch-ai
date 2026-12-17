import random

import pytest

from app.evaluation.judge_validation import (
    LabelClaim,
    LabelItem,
    agreement_report,
    items_from_records,
    sample_items,
)
from app.evaluation.review import ReviewLog, apply_decisions
from app.schemas.evaluation import EvalExample, Evidence, QuestionType


def candidate(qid: str, qtype: QuestionType = QuestionType.FACTUAL) -> EvalExample:
    return EvalExample(
        id=qid,
        question=f"Question {qid}?",
        reference_answer="Answer.",
        evidence=[Evidence(doc="Guide", page=1, text="Some quoted text here.")],
        type=qtype,
        difficulty="easy",
    )


# -----------------------------
# Review
# -----------------------------


def test_apply_decisions_keeps_drops_and_edits() -> None:
    candidates = [candidate("a"), candidate("b"), candidate("c", QuestionType.NUMERIC)]
    log = ReviewLog()
    log.decide("a", "keep", edits={"question": "Better question?", "difficulty": "hard"})
    log.decide("b", "drop", reason="trivial")

    kept, stats = apply_decisions(candidates, log)

    assert [e.id for e in kept] == ["a"]
    assert kept[0].question == "Better question?"
    assert kept[0].difficulty == "hard"
    assert kept[0].meta["reviewed"] is True
    assert kept[0].meta["edited_fields"] == ["difficulty", "question"]
    assert stats["undecided"] == 1
    assert stats["drop_reasons"] == {"trivial": 1}
    assert stats["edited"] == 1


def test_review_log_round_trip_and_pending(tmp_path) -> None:
    path = tmp_path / "decisions.json"
    log = ReviewLog()
    log.decide("a", "keep")
    log.save(path)

    loaded = ReviewLog.load(path)

    assert [c.id for c in loaded.pending([candidate("a"), candidate("b")])] == ["b"]
    assert ReviewLog.load(tmp_path / "missing.json").decisions == {}


def test_cannot_edit_evidence() -> None:
    with pytest.raises(ValueError):
        ReviewLog().decide("a", "keep", edits={"evidence": "x"})


def test_decisions_for_unknown_ids_are_rejected() -> None:
    log = ReviewLog()
    log.decide("zzz", "keep")

    with pytest.raises(ValueError):
        apply_decisions([candidate("a")], log)


def test_invalid_edit_is_caught_by_schema() -> None:
    log = ReviewLog()
    log.decide("a", "keep", edits={"difficulty": "impossible"})

    with pytest.raises(ValueError):
        apply_decisions([candidate("a")], log)


# -----------------------------
# Judge validation
# -----------------------------


def record(qid: str, refusal: bool, supported: list[bool]) -> dict:
    return {
        "id": qid,
        "type": "factual",
        "question": "q?",
        "answer": "a",
        "contexts": [{"doc": "Guide", "page": 1, "text": "t", "chunk_index": 0}],
        "judgment": {
            "is_refusal": refusal,
            "claims": [
                {"text": f"c{i}", "citations": [1], "supported_by_citations": s, "supported_by_any_passage": s}
                for i, s in enumerate(supported)
            ],
        },
    }


def test_items_from_records_skips_unjudged() -> None:
    records = [record("a", False, [True]), {"id": "b", "type": "factual", "answer": None, "judgment": None}]

    items = items_from_records(records)

    assert [i.id for i in items] == ["a"]
    assert items[0].passages[0]["n"] == 1
    assert items[0].claims[0].judge_supported is True


def test_sample_includes_refusals() -> None:
    items = items_from_records(
        [record(f"r{i}", True, []) for i in range(10)] + [record(f"a{i}", False, [True]) for i in range(30)]
    )

    picked = sample_items(items, 20, random.Random(0))

    assert len(picked) == 20
    assert sum(i.judge_refusal for i in picked) == 5


def test_sample_tops_up_when_few_answers() -> None:
    items = items_from_records([record(f"r{i}", True, []) for i in range(10)] + [record("a", False, [True])])

    assert len(sample_items(items, 8, random.Random(0))) == 8


def test_agreement_report_counts_only_labelled() -> None:
    def item(qid: str, judge: list[bool], human: list[bool] | None, j_ref: bool = False, h_ref: bool | None = False) -> LabelItem:
        return LabelItem(
            id=qid, type="factual", question="q", answer="a", passages=[],
            claims=[
                LabelClaim(text="c", judge_supported=j, human_supported=None if human is None else h)
                for j, h in zip(judge, human or [None] * len(judge), strict=True)
            ],
            judge_refusal=j_ref,
            human_refusal=h_ref,
        )

    items = [
        item("a", [True, True], [True, False]),
        item("b", [False], [False]),
        item("c", [], [], j_ref=True, h_ref=True),
        item("d", [True], None, h_ref=None),  # unlabelled
    ]

    report = agreement_report(items)

    assert report["n_labelled"] == 3
    assert report["claims"]["n"] == 3
    assert report["claims"]["agreement"] == pytest.approx(2 / 3)
    assert report["claims"]["confusion"]["judge_only"] == 1
    assert report["refusal"]["agreement"] == 1.0
    assert report["faithfulness_mean_abs_diff"] == pytest.approx(0.25)
