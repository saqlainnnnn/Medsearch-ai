import json

import pytest

from app.evaluation.judge import (
    UNANSWERABLE_REFERENCE,
    AnswerJudge,
    ClaimVerdict,
    JudgeError,
    Judgment,
)
from app.schemas.document import Chunk
from app.schemas.retrieval import RetrievedChunk, RetrieverType
from tests.evaluation.fakes import ScriptedLLM

DOC_ID = "00000000-0000-0000-0000-000000000001"


def context(text: str, page: int = 3) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            document_id=DOC_ID,
            chunk_index=0,
            content=text,
            token_count=3,
            source_title="Guide",
            page_number=page,
        ),
        retrieval_score=1.0,
        rank=1,
        retriever=RetrieverType.HYBRID,
    )


def claim(by_citation: bool, by_any: bool) -> ClaimVerdict:
    return ClaimVerdict(
        text="c",
        citations=[1],
        supported_by_citations=by_citation,
        supported_by_any_passage=by_any,
    )


def test_scores_from_claims() -> None:
    judgment = Judgment(
        claims=[claim(True, True), claim(False, True), claim(False, False), claim(True, True)],
        is_refusal=False,
        relevance=5,
        correctness=3,
    )

    assert judgment.faithfulness == 0.5
    assert judgment.groundedness == 0.75
    assert judgment.relevance_score == 1.0
    assert judgment.correctness_score == 0.5


def test_no_claims_gives_no_faithfulness() -> None:
    judgment = Judgment(is_refusal=True, relevance=3)

    assert judgment.faithfulness is None
    assert judgment.groundedness is None
    assert judgment.correctness_score is None


def test_judge_parses_output_and_renders_prompt() -> None:
    output = {
        "claims": [
            {"text": "x", "citations": [1], "supported_by_citations": True, "supported_by_any_passage": True}
        ],
        "is_refusal": False,
        "relevance": 4,
        "correctness": 5,
    }
    llm = ScriptedLLM(lambda p: "Sure:\n" + json.dumps(output))
    judge = AnswerJudge(llm)

    judgment, response = judge.judge(
        question="What is A1C?",
        answer="A1C is a test [1].",
        contexts=[context("A1C measures average glucose.")],
        reference_answer="A blood test.",
    )

    assert judgment.relevance == 4
    assert judgment.faithfulness == 1.0
    assert response.model == "fake-model"
    prompt = llm.prompts[0]
    assert "What is A1C?" in prompt
    assert "A blood test." in prompt
    assert "[1] (Guide" in prompt
    assert "A1C measures average glucose." in prompt
    assert "{question}" not in prompt


def test_unanswerable_reference_forces_null_correctness() -> None:
    llm = ScriptedLLM(
        lambda p: json.dumps({"claims": [], "is_refusal": True, "relevance": 3, "correctness": 2})
    )

    judgment, _ = AnswerJudge(llm).judge("q", "I don't know.", [], None)

    assert judgment.correctness is None
    assert UNANSWERABLE_REFERENCE in llm.prompts[0]
    assert "(none)" in llm.prompts[0]


@pytest.mark.parametrize(
    "output",
    ["not json at all", json.dumps({"claims": [], "is_refusal": False, "relevance": 9})],
)
def test_bad_judge_output_raises(output: str) -> None:
    with pytest.raises(JudgeError):
        AnswerJudge(ScriptedLLM(lambda p: output)).judge("q", "a", [], "r")
