from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RetrievalMetrics(BaseModel):
    """
    Metrics evaluating retrieval quality.
    """

    model_config = ConfigDict(extra="forbid")

    recall_at_k: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Recall@K score.",
    )

    precision_at_k: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Precision@K score.",
    )

    mrr: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Mean Reciprocal Rank.",
    )

    hit_rate: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Hit Rate.",
    )

    ndcg: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized Discounted Cumulative Gain.",
    )


class GenerationMetrics(BaseModel):
    """
    Metrics evaluating answer quality.
    """

    model_config = ConfigDict(extra="forbid")

    faithfulness: float = Field(
        ...,
        ge=0.0,
        le=1.0,
    )

    answer_relevance: float = Field(
        ...,
        ge=0.0,
        le=1.0,
    )

    context_precision: float = Field(
        ...,
        ge=0.0,
        le=1.0,
    )

    context_recall: float = Field(
        ...,
        ge=0.0,
        le=1.0,
    )


class EvaluationResult(BaseModel):
    """
    Complete evaluation results for a query.
    """

    model_config = ConfigDict(extra="forbid")

    evaluation_id: UUID = Field(
        default_factory=uuid4,
    )

    query_id: UUID = Field(
        ...,
        description="Query being evaluated.",
    )

    retrieval: RetrievalMetrics

    generation: GenerationMetrics

    evaluated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
    )

# ==========================
# Evaluation dataset
# ==========================

class QuestionType(str, Enum):
    """
    Kinds of evaluation question, each probing a different failure mode.
    """

    FACTUAL = "factual"
    PARAPHRASED = "paraphrased"  # low lexical overlap with the source
    MULTI_HOP = "multi_hop"  # needs two passages
    NUMERIC = "numeric"  # exact value from text or a table
    UNANSWERABLE = "unanswerable"  # plausible, but not covered by the corpus
    FOLLOW_UP = "follow_up"  # depends on a previous conversational turn


class Evidence(BaseModel):
    """
    Supporting text for an answer, located by document and page.

    Stored as text, not chunk IDs, so the dataset stays valid when the
    chunking changes: relevance is recomputed by matching this text
    against whatever chunks the current index holds.
    """

    model_config = ConfigDict(extra="forbid")

    doc: str = Field(..., description="Document title (PDF file stem).")
    page: int = Field(..., ge=1)
    text: str = Field(..., min_length=1, description="Verbatim supporting quote.")


class Turn(BaseModel):
    """
    One earlier message in a conversation.
    """

    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1)


class EvalExample(BaseModel):
    """
    One evaluation question.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    history: list[Turn] = Field(default_factory=list)
    reference_answer: str = Field(..., min_length=1)
    evidence: list[Evidence] = Field(default_factory=list)
    type: QuestionType
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    answerable: bool = True
    meta: dict[str, Any] = Field(
        default_factory=dict,
        description="Provenance (generator model, prompt version, source passages).",
    )

    @model_validator(mode="after")
    def _check_consistency(self) -> EvalExample:
        if self.answerable and not self.evidence:
            raise ValueError("Answerable examples need at least one evidence quote.")
        if not self.answerable and self.evidence:
            raise ValueError("Unanswerable examples must not have evidence.")
        if (self.type == QuestionType.UNANSWERABLE) == self.answerable:
            raise ValueError("type 'unanswerable' and answerable=False go together.")
        if self.type == QuestionType.FOLLOW_UP and not self.history:
            raise ValueError("Follow-up questions need a conversation history.")
        return self
