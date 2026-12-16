from collections import Counter

from app.evaluation.dataset import read_examples, stratified_split, write_examples
from app.schemas.evaluation import EvalExample, Evidence, QuestionType


def make(i: int, qtype: QuestionType) -> EvalExample:
    answerable = qtype != QuestionType.UNANSWERABLE
    return EvalExample(
        id=f"{qtype.value}-{i:03d}",
        question=f"Question {i}?",
        reference_answer="Answer.",
        evidence=[Evidence(doc="D", page=1, text="some quoted supporting text")] if answerable else [],
        type=qtype,
        answerable=answerable,
    )


def test_round_trip(tmp_path) -> None:
    examples = [make(1, QuestionType.FACTUAL), make(2, QuestionType.UNANSWERABLE)]

    write_examples(tmp_path / "d.jsonl", examples)

    assert read_examples(tmp_path / "d.jsonl") == examples


def test_stratified_split_keeps_type_mix_and_is_deterministic() -> None:
    examples = [make(i, QuestionType.FACTUAL) for i in range(20)] + [make(i, QuestionType.UNANSWERABLE) for i in range(5)] + [make(1, QuestionType.NUMERIC), make(2, QuestionType.NUMERIC)]

    dev, held = stratified_split(examples, 0.2, seed=1)
    dev2, held2 = stratified_split(list(reversed(examples)), 0.2, seed=1)

    assert Counter(e.type for e in held) == {QuestionType.FACTUAL: 4, QuestionType.UNANSWERABLE: 1, QuestionType.NUMERIC: 1}
    assert not {e.id for e in dev} & {e.id for e in held}
    assert len(dev) + len(held) == len(examples)
    assert (dev, held) == (dev2, held2)
