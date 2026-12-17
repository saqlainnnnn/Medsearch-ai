import json

from app.evaluation.datagen import filters
from app.evaluation.datagen.sampler import PageText
from app.schemas.document import Chunk
from app.schemas.evaluation import EvalExample, Evidence, QuestionType
from app.schemas.retrieval import RetrievedChunk, RetrieverType
from tests.evaluation.fakes import ScriptedLLM

PAGE_TEXT = (
    "Metformin is the preferred initial pharmacologic agent for type 2 diabetes. "
    "Annual dilated eye examinations are recommended for adults with diabetes."
)
PAGES = {
    ("Guide", 3): PageText(doc="Guide", page=3, text=PAGE_TEXT),
    ("Guide", 4): PageText(doc="Guide", page=4, text="Foot examinations should be performed at every visit by the care team."),
}


def example(
    question: str = "Which drug should usually be tried first for type 2 diabetes?",
    quote: str = "preferred initial pharmacologic agent for type 2 diabetes",
    page: int = 3,
    qtype: QuestionType = QuestionType.FACTUAL,
    id: str = "factual-001",
    passage: str = PAGE_TEXT,
) -> EvalExample:
    return EvalExample(
        id=id,
        question=question,
        reference_answer="Metformin.",
        evidence=[Evidence(doc="Guide", page=page, text=quote)],
        type=qtype,
        meta={"passages": [{"doc": "Guide", "page": page, "text": passage}]},
    )


def test_evidence_on_page_passes() -> None:
    assert filters.check_evidence(example(), PAGES) is None


def test_quote_not_on_page_is_rejected() -> None:
    assert filters.check_evidence(example(quote="metformin is contraindicated in all adults"), PAGES) == "quote_not_on_page"


def test_quote_on_wrong_page_is_rejected() -> None:
    assert filters.check_evidence(example(page=4), PAGES) == "quote_not_on_page"


def test_short_quote_is_rejected() -> None:
    assert filters.check_evidence(example(quote="type 2"), PAGES) == "quote_too_short"


def test_multi_hop_needs_two_pages() -> None:
    ex = example(qtype=QuestionType.MULTI_HOP)

    assert filters.check_evidence(ex, PAGES) == "multi_hop_single_page"


def test_longest_shared_run() -> None:
    assert filters.longest_shared_run(list("abcdxyz"), list("zzbcdxq")) == 4


def test_question_copying_source_is_rejected() -> None:
    ex = example(question="Is metformin the preferred initial pharmacologic agent for type 2 diabetes?")

    assert filters.check_copying(ex) == "copies_source"


def test_original_question_passes_copy_check() -> None:
    assert filters.check_copying(example()) is None


def test_paraphrase_with_high_overlap_is_rejected() -> None:
    ex = example(question="Which pharmacologic agent is preferred initially?", qtype=QuestionType.PARAPHRASED)

    assert filters.check_copying(ex) == "paraphrase_overlap"


def test_real_paraphrase_passes() -> None:
    ex = example(question="What pill do doctors usually start with for adult-onset sugar problems?", qtype=QuestionType.PARAPHRASED)

    assert filters.check_copying(ex) is None


def test_near_duplicates_keep_first() -> None:
    vectors = {"q one": [1.0, 0.0], "q one again": [0.99, 0.05], "q two": [0.0, 1.0]}
    exs = [example(question=q, id=f"factual-00{i}") for i, q in enumerate(vectors, start=1)]

    dups = filters.find_near_duplicates(exs, lambda q: vectors[q])

    assert dups == {"factual-002": "factual-001"}


def test_trivial_questions_are_rejected() -> None:
    exs = [example(id="factual-001"), example(id="factual-002", question="What is the HbA1c cutoff on page nine?")]

    answerer = ScriptedLLM(lambda p: json.dumps({"answers": [{"id": "1", "answer": "Metformin"}, {"id": "2", "answer": "I don't know"}]}))
    grader = ScriptedLLM(lambda p: json.dumps({"grades": [{"id": "1", "correct": True}, {"id": "2", "correct": False}]}))

    result = filters.check_trivial(exs, answerer, grader)

    assert result.rejected == {"factual-001": "answerable_closed_book"}
    assert result.calls == 2
    assert "I don't know" in grader.prompts[0]
    assert "Metformin." in grader.prompts[0]  # reference included


def test_trivial_check_counts_errors_and_keeps_questions() -> None:
    result = filters.check_trivial([example()], ScriptedLLM(lambda p: "garbage"), ScriptedLLM(lambda p: "{}"))

    assert result.rejected == {}
    assert result.errors == 1


def unanswerable(id: str, question: str) -> EvalExample:
    return EvalExample(id=id, question=question, reference_answer="Not covered.", type=QuestionType.UNANSWERABLE, answerable=False)


def test_unanswerable_that_retrieval_can_answer_is_rejected() -> None:
    exs = [unanswerable("unanswerable-001", "What is the first-line drug?"), unanswerable("unanswerable-002", "What is the dose of drug X?")]
    chunk = RetrievedChunk(
        chunk=Chunk(document_id="00000000-0000-0000-0000-000000000001", chunk_index=0, content=PAGE_TEXT),
        retrieval_score=1.0, rank=1, retriever=RetrieverType.HYBRID,
    )
    checker = ScriptedLLM(lambda p: json.dumps({"results": [{"id": "1", "answerable": True}, {"id": "2", "answerable": False}]}))

    result = filters.check_unanswerable(exs, lambda q: [chunk], checker)

    assert result.rejected == {"unanswerable-001": "answerable_after_all"}
    assert "Metformin is the preferred" in checker.prompts[0]
