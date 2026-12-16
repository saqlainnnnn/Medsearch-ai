from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.document import Chunk
from app.schemas.document import EmbeddedChunk


class RetrieverType(str, Enum):
    """
    Supported retrieval strategies.
    """

    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"


class SearchQuery(BaseModel):
    """
    Represents a user query throughout the retrieval pipeline.
    """

    model_config = ConfigDict(extra="forbid")

    query_id: UUID = Field(
        default_factory=uuid4,
        description="Unique query identifier.",
    )

    query: str = Field(
        ...,
        min_length=1,
        description="Original user query.",
    )

    rewritten_query: str | None = Field(
        default=None,
        description="Query after rewriting.",
    )

    top_k: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Number of chunks to return after reranking. None uses the "
            "service default (settings.final_top_k). The number of "
            "first-stage candidates is a service setting, not part of the query."
        ),
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="Timestamp when the query was created.",
    )


class RetrievedChunk(BaseModel):
    """
    A chunk returned by a retriever.
    """

    model_config = ConfigDict(extra="forbid")

    chunk: Chunk = Field(
        ...,
        description="Retrieved document chunk.",
    )

    # No lower bound: the meaning of the score depends on `retriever`.
    # FAISS inner products lie in [-1, 1] and cross-encoder logits are
    # unbounded, so both can be negative. Compare scores only within one
    # ranking, never across retrievers.
    retrieval_score: float = Field(
        ...,
        description=(
            "Relevance score from the stage that produced this ranking. "
            "Its scale depends on the retriever/reranker and may be negative."
        ),
    )

    rank: int = Field(
        ...,
        ge=1,
        description="Rank assigned by the retriever.",
    )

    retriever: RetrieverType = Field(
        ...,
        description="Retriever that produced this result.",
    )


class RetrievalResult(BaseModel):
    """
    Complete retrieval output for a query.
    """

    model_config = ConfigDict(extra="forbid")

    query: SearchQuery = Field(
        ...,
        description="Search query used for retrieval.",
    )

    retrieved_chunks: list[RetrievedChunk] = Field(
        default_factory=list,
        description="Retrieved chunks ordered by rank.",
    )

    retriever: RetrieverType = Field(
        ...,
        description="Retriever used to generate the result.",
    )

    latency_ms: float = Field(
        default=0.0,
        ge=0.0,
        description="Retrieval latency in milliseconds.",
    )

    @property
    def total_chunks(self) -> int:
        """
        Returns the number of retrieved chunks.
        """
        return len(self.retrieved_chunks)