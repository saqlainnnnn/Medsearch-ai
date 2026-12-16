import json
import random
import re

from app.evaluation.datagen.generator import (
    TYPE_MIX,
    Job,
    QuestionGenerator,
    passages_needed,
    plan_jobs,
    type_counts,
)
from app.evaluation.datagen.sampler import Passage
from app.schemas.evaluation import QuestionType
from tests.evaluation.fakes import ScriptedLLM


def passage(i: int, doc: str = "Guide", page: int | None = None, numbers: bool = False) -> Passage:
    text = f"Passage {i} says insulin therapy lowers glucose in adults with diabetes."
    if numbers:
        text = f"In 2016, 45 % of 1200 adults (n = {i}) reported 3 visits."
    return Passage(id=f"{doc}:{i}", doc=doc, page=page or i, text=text)


def test_type_counts_follow_mix_and_sum() -> None:
    counts = type_counts(200)

    assert sum(counts.values()) == 200
    assert counts[QuestionType.FACTUAL] == 80
    assert counts[QuestionType.UNANSWERABLE] == 30
    assert counts[QuestionType.FOLLOW_UP] == 10


def test_passages_needed_counts_pairs_and_skips_unanswerable() -> None:
    counts = {QuestionType.FACTUAL: 4, QuestionType.MULTI_HOP: 2, QuestionType.UNANSWERABLE: 3}

    assert passages_needed(counts) == 8


def test_plan_assigns_numeric_to_number_dense_passages() -> None:
    passages = [passage(i) for i in range(8)] + [passage(100 + i, numbers=True) for i in range(2)]
    counts = {QuestionType.NUMERIC: 2, QuestionType.FACTUAL: 8}

    jobs = plan_jobs(passages, counts, {}, random.Random(0))

    numeric = [j for j in jobs if j.type == QuestionType.NUMERIC]
    assert all("%" in j.passages[0].text for j in numeric)


def test_plan_pairs_multi_hop_within_one_document_across_pages() -> None:
    passages = [passage(i, doc="A") for i in range(4)] + [passage(i, doc="B") for i in range(4)]
    counts = {QuestionType.MULTI_HOP: 3, QuestionType.FACTUAL: 2}

    jobs = plan_jobs(passages, counts, {}, random.Random(1))

    for job in (j for j in jobs if j.type == QuestionType.MULTI_HOP):
        a, b = job.passages
        assert a.doc == b.doc and a.page != b.page


def test_plan_ids_are_unique_and_typed() -> None:
    jobs = plan_jobs([passage(i) for i in range(3)], {QuestionType.FACTUAL: 3}, {"Guide": 2}, random.Random(0))

    assert [j.id for j in jobs] == ["factual-001", "factual-002", "factual-003", "unanswerable-001", "unanswerable-002"]


def single_responder(prompt: str) -> str:
    ids = re.findall(r"^(P\d+) \(document", prompt, flags=re.MULTILINE)
    items = []
    for pid in ids:
        text = re.search(rf"^{pid} \(document: [^)]*\):\n(.*)$", prompt, flags=re.MULTILINE).group(1)
        items.append({
            "passage_id": pid,
            "question": f"What does item {pid} report?",
            "reference_answer": "It reports insulin therapy.",
            "evidence": [" ".join(text.split()[2:9])],
            "difficulty": "easy",
        })
    return json.dumps({"items": items})


def test_generator_batches_and_maps_items_back_to_passages() -> None:
    llm = ScriptedLLM(single_responder)
    jobs = [Job(id=f"factual-{i:03d}", type=QuestionType.FACTUAL, passages=[passage(i)]) for i in range(1, 8)]

    outcome = QuestionGenerator(llm, {}, batch_size=5).generate(jobs)

    assert outcome.calls == 2  # 5 + 2
    assert len(outcome.examples) == 7
    ex = outcome.examples[0]
    assert ex.evidence[0].doc == "Guide" and ex.evidence[0].page == 1
    assert ex.evidence[0].text in jobs[0].passages[0].text
    assert ex.meta["passages"][0]["text"] == jobs[0].passages[0].text


def test_generator_records_missing_and_invalid_items() -> None:
    def respond(prompt: str) -> str:
        return json.dumps({"items": [
            {"passage_id": "P1", "question": "Q?", "reference_answer": "A.", "evidence": ["one two three four five six"]},
            {"passage_id": "P2", "question": "Q2?"},  # missing fields
        ]})

    jobs = [Job(id=f"factual-{i:03d}", type=QuestionType.FACTUAL, passages=[passage(i)]) for i in range(1, 4)]

    outcome = QuestionGenerator(ScriptedLLM(respond), {}).generate(jobs)

    assert [e.id for e in outcome.examples] == ["factual-001"]
    assert outcome.failed["factual-002"].startswith("invalid_item")
    assert outcome.failed["factual-003"] == "missing_from_batch"


def test_generator_survives_unparseable_batch() -> None:
    jobs = [Job(id="factual-001", type=QuestionType.FACTUAL, passages=[passage(1)])]

    outcome = QuestionGenerator(ScriptedLLM(lambda p: "not json"), {}).generate(jobs)

    assert outcome.examples == []
    assert outcome.failed["factual-001"].startswith("unparseable_batch")


def test_multi_hop_evidence_maps_to_both_pages() -> None:
    def respond(prompt: str) -> str:
        return json.dumps({"items": [{
            "pair_id": "Q1", "question": "Compare?", "reference_answer": "Both.",
            "evidence": [{"passage": "A", "quote": "a quote"}, {"passage": "b", "quote": "b quote"}],
            "difficulty": "hard",
        }]})

    job = Job(id="multi_hop-001", type=QuestionType.MULTI_HOP, passages=[passage(1, page=3), passage(2, page=7)])

    ex = QuestionGenerator(ScriptedLLM(respond), {}).generate([job]).examples[0]

    assert [(e.page, e.text) for e in ex.evidence] == [(3, "a quote"), (7, "b quote")]


def test_follow_up_builds_history() -> None:
    def respond(prompt: str) -> str:
        return json.dumps({"items": [{
            "passage_id": "P1", "first_question": "What lowers glucose?", "first_answer": "Insulin.",
            "question": "Is it safe for older adults?", "reference_answer": "Yes.",
            "evidence": ["insulin therapy lowers glucose in adults"],
        }]})

    job = Job(id="follow_up-001", type=QuestionType.FOLLOW_UP, passages=[passage(1)])

    ex = QuestionGenerator(ScriptedLLM(respond), {}).generate([job]).examples[0]

    assert [t.role for t in ex.history] == ["user", "assistant"]
    assert ex.question == "Is it safe for older adults?"


def test_unanswerable_items_have_no_evidence() -> None:
    def respond(prompt: str) -> str:
        assert "SAMPLE EXCERPTS" in prompt and "- excerpt one" in prompt
        return json.dumps({"items": [{"question": "What is the dose of drug X?", "why_unanswerable": "Not covered."}]})

    job = Job(id="unanswerable-001", type=QuestionType.UNANSWERABLE, doc="Guide")

    ex = QuestionGenerator(ScriptedLLM(respond), {"Guide": ["excerpt one"]}).generate([job]).examples[0]

    assert ex.answerable is False and ex.evidence == []
    assert ex.meta["why_unanswerable"] == "Not covered."


def test_mix_sums_to_one() -> None:
    assert abs(sum(TYPE_MIX.values()) - 1.0) < 1e-9


def test_llm_error_fails_the_batch_but_not_the_run() -> None:
    from app.evaluation.datagen.generator import Job, QuestionGenerator
    from app.evaluation.datagen.sampler import Passage
    from app.llm.exceptions import LLMError
    from app.schemas.evaluation import QuestionType
    from tests.evaluation.fakes import ScriptedLLM

    def boom(prompt: str) -> str:
        raise LLMError("request too large")

    passage = Passage(id="p1", doc="Guide", page=1, text="Some passage text.")
    jobs = [Job(id=f"factual-00{i}", type=QuestionType.FACTUAL, passages=[passage]) for i in range(1, 3)]

    outcome = QuestionGenerator(ScriptedLLM(boom), {}).generate(jobs)

    assert outcome.examples == []
    assert outcome.failed == {"factual-001": "llm_error", "factual-002": "llm_error"}
