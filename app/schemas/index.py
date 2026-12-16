from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

# 2: versioned layout, stored embeddings and parents, document ids.
INDEX_SCHEMA_VERSION = 2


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
    options: dict[str, Any] = Field(
        default_factory=dict,
        description="Chunker-specific settings (parent size, section handling, loader).",
    )


class IndexedDocument(BaseModel):
    """
    One source document stored in an index.
    """

    model_config = ConfigDict(extra="forbid")

    document_id: UUID
    source: str = Field(..., description="File name of the source document.")
    title: str
    sha256: str = Field(..., min_length=64, max_length=64)
    page_count: int = Field(..., ge=0)
    chunk_count: int = Field(..., ge=0)
    parent_count: int = Field(default=0, ge=0)


class IndexChanges(BaseModel):
    """
    What an index version changed relative to the one before it.
    """

    model_config = ConfigDict(extra="forbid")

    full_rebuild: bool = False
    added: list[str] = Field(default_factory=list)
    updated: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)
    renamed: dict[str, str] = Field(default_factory=dict, description="old name -> new name")
    unchanged: list[str] = Field(default_factory=list)


class IndexManifest(BaseModel):
    """
    Describes a persisted index, so a loader can check it is compatible
    with the running configuration before using it.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: int = Field(default=INDEX_SCHEMA_VERSION)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    version: str | None = Field(default=None, description="Set by the store on save.")
    previous_version: str | None = None
    embedding_model: str
    embedding_dimension: int = Field(..., ge=1)
    chunker: ChunkerConfig
    documents: list[IndexedDocument] = Field(default_factory=list)
    chunk_count: int = Field(..., ge=0)
    parent_count: int = Field(default=0, ge=0)
    changes: IndexChanges = Field(default_factory=IndexChanges)
