"""
LLM-as-judge for generated answers.

One judge call per answer returns every generation metric (claims with
support verdicts, refusal, relevance, correctness). Separate calls per
metric would give each a cleaner context, but under a 100-requests/day
free-tier quota a run would take days. The cost of combining them is
measured, not assumed: scripts in eval/ sample judgments for human
labelling and report agreement.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.evaluation.jsonutil import JSONExtractionError, extract_json_object
from app.evaluation.prompts import PromptTemplate, load_prompt
from app.llm.base import BaseLLM, LLMResponse
from app.llm.exceptions import LLMError
from app.prompts.medical_prompt import format_source_label
from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

JUDGE_PROMPT = "judge_answer_v1"
UNANSWERABLE_REFERENCE = (
    "Not answerable: the source documents do not contain this information."
)


class JudgeError(LLMError):
    """
    Raised when the judge's output cannot be parsed.
    """


class ClaimVerdict(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text: str
    citations: list[int] = Field(default_factory=list)
    supported_by_citations: bool
    supported_by_any_passage: bool


class Judgment(BaseModel):
    """
    The judge's verdict on one answer, plus derived scores.
    """

    model_config = ConfigDict(extra="ignore")

    claims: list[ClaimVerdict] = Field(default_factory=list)
    is_refusal: bool
    relevance: int = Field(..., ge=1, le=5)
    correctness: int | None = Field(default=None, ge=1, le=5)

    @property
    def faithfulness(self) -> float | None:
        """
        Share of claims supported by the passages they cite. None when
        the answer makes no claims (e.g. a refusal).
        """
        if not self.claims:
            return None
        return sum(c.supported_by_citations for c in self.claims) / len(self.claims)

    @property
    def groundedness(self) -> float | None:
        """
        Share of claims supported by any passage, cited or not. The gap
        between this and faithfulness is mis-citation, not hallucination.
        """
        if not self.claims:
            return None
        return sum(c.supported_by_any_passage for c in self.claims) / len(self.claims)

    @property
    def relevance_score(self) -> float:
        return (self.relevance - 1) / 4

    @property
    def correctness_score(self) -> float | None:
        return None if self.correctness is None else (self.correctness - 1) / 4


def format_passages(contexts: Sequence[RetrievedChunk]) -> str:
    if not contexts:
        return "(none)"
    return "\n\n".join(
        f"[{i}] ({format_source_label(c.chunk)})\n{c.chunk.content}"
        for i, c in enumerate(contexts, start=1)
    )


class AnswerJudge:
    """
    Judges answers with a fixed, versioned prompt.

    The judge LLM should be built with temperature 0 and wrapped in a
    CachedLLM so judgments are reproducible and reruns are free.
    """

    def __init__(
        self,
        llm: BaseLLM,
        prompt: PromptTemplate | None = None,
    ) -> None:
        self._llm = llm
        self._prompt = prompt or load_prompt(JUDGE_PROMPT)

    @property
    def prompt(self) -> PromptTemplate:
        return self._prompt

    @property
    def model(self) -> str:
        return self._llm.model

    def build_prompt(
        self,
        question: str,
        answer: str,
        contexts: Sequence[RetrievedChunk],
        reference_answer: str | None,
    ) -> str:
        return self._prompt.render(
            question=question,
            reference_answer=reference_answer or UNANSWERABLE_REFERENCE,
            passages=format_passages(contexts),
            answer=answer,
        )

    def judge(
        self,
        question: str,
        answer: str,
        contexts: Sequence[RetrievedChunk],
        reference_answer: str | None,
    ) -> tuple[Judgment, LLMResponse]:
        """
        Raises
        ------
        JudgeError
            If the judge output is not valid JSON in the expected shape.
        LLMError
            If the judge call fails.
        """
        response = self._llm.complete(
            self.build_prompt(question, answer, contexts, reference_answer)
        )

        try:
            judgment = Judgment.model_validate(extract_json_object(response.text))
        except (JSONExtractionError, ValidationError) as exc:
            raise JudgeError(f"Unparseable judge output: {exc}") from exc

        if reference_answer is None and judgment.correctness is not None:
            judgment = judgment.model_copy(update={"correctness": None})

        return judgment, response
