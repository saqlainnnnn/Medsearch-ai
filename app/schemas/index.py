from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field

INDEX_SCHEMA_VERSION = 1


class ChunkerConfig(BaseModel):
    """
    Chunker settings an index was built with.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., description="Chunker class name.")
    chunk_size: int = Field(..., ge=1)
    chunk_overlap: int = Field(..., ge=0)
    unit: str = Field(
        default="tokens",
        description="Unit of chunk_size and chunk_overlap.",
    )
    tokenizer: str | None = Field(
        default=None,
        description="Tokenizer used to measure chunk length.",
    )


class IndexedDocument(BaseModel):
    """
    One source document stored in an index.
    """

    model_config = ConfigDict(extra="forbid")

    source: str = Field(..., description="File name of the source document.")
    title: str
    sha256: str = Field(..., min_length=64, max_length=64)
    page_count: int = Field(..., ge=0)
    chunk_count: int = Field(..., ge=0)


class IndexManifest(BaseModel):
    """
    Describes a persisted index, so a loader can check it is compatible
    with the running configuration before using it.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(default=INDEX_SCHEMA_VERSION)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    embedding_model: str
    embedding_dimension: int = Field(..., ge=1)
    chunker: ChunkerConfig
    documents: list[IndexedDocument] = Field(default_factory=list)
    chunk_count: int = Field(..., ge=0)
