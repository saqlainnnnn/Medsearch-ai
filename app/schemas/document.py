from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DocumentMetadata(BaseModel):
    """
    Metadata describing a medical document.
    """

    model_config = ConfigDict(extra="forbid")

    title: str = Field(
        ...,
        description="Title of the document."
    )

    authors: list[str] = Field(
        default_factory=list,
        description="List of document authors."
    )

    journal: str | None = Field(
        default=None,
        description="Journal or publication name."
    )

    publication_year: int | None = Field(
        default=None,
        ge=1900,
        le=datetime.now().year,
        description="Publication year."
    )

    doi: str | None = Field(
        default=None,
        description="Digital Object Identifier."
    )

    source: str = Field(
        ...,
        description="Source of the document (PubMed, WHO, NIH, CDC, etc.)."
    )

    url: str | None = Field(
        default=None,
        description="Original document URL."
    )

    keywords: list[str] = Field(
        default_factory=list,
        description="Keywords extracted from the document."
    )


class PageSpan(BaseModel):
    """
    Character range that one PDF page occupies inside Document.content.

    Spans are half-open: ``content[start_char:end_char]`` is the page text.
    """

    model_config = ConfigDict(extra="forbid")

    page_number: int = Field(..., ge=1, description="1-based PDF page.")
    start_char: int = Field(..., ge=0)
    end_char: int = Field(..., ge=0)

    @model_validator(mode="after")
    def _check_range(self) -> PageSpan:
        if self.end_char < self.start_char:
            raise ValueError("end_char must be >= start_char.")
        return self


class SectionSpan(BaseModel):
    """
    Character range of one section of Document.content, from its heading
    up to the next heading. Half-open, like PageSpan.
    """

    model_config = ConfigDict(extra="forbid")

    title: str = Field(..., description="The section's own heading.")
    level: int = Field(..., ge=1, description="1 = largest heading style.")
    path: list[str] = Field(
        default_factory=list,
        description="Headings from the top level down to this section.",
    )
    start_char: int = Field(..., ge=0)
    end_char: int = Field(..., ge=0)

    @model_validator(mode="after")
    def _check_range(self) -> SectionSpan:
        if self.end_char < self.start_char:
            raise ValueError("end_char must be >= start_char.")
        return self


class Document(BaseModel):
    """
    Represents one processed medical document.
    """

    model_config = ConfigDict(extra="forbid")

    document_id: UUID = Field(
        default_factory=uuid4,
        description="Unique document identifier."
    )

    metadata: DocumentMetadata

    content: str = Field(
        ...,
        min_length=1,
        description="Cleaned full document text."
    )

    pages: list[PageSpan] = Field(
        default_factory=list,
        description=(
            "Where each PDF page sits in `content`. Empty when the document "
            "did not come from a paginated source."
        ),
    )

    sections: list[SectionSpan] = Field(
        default_factory=list,
        description=(
            "Sections in order, from a layout-aware loader. Empty when no "
            "headings were detected."
        ),
    )

    language: str = Field(
        default="en",
        description="Document language."
    )

    word_count: int = Field(
        default=0,
        ge=0,
        description="Total number of words."
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC)
    )

    def pages_for_range(
        self,
        start_char: int,
        end_char: int,
    ) -> tuple[int | None, int | None]:
        """
        Return the first and last page that overlap ``content[start:end]``.

        Returns ``(None, None)`` when the document has no page spans.
        """
        overlapping = [
            span.page_number
            for span in self.pages
            if span.start_char < end_char and span.end_char > start_char
        ]

        if not overlapping:
            return None, None

        return min(overlapping), max(overlapping)


class Chunk(BaseModel):
    """
    Represents one searchable chunk of a document.
    """

    model_config = ConfigDict(extra="forbid")

    chunk_id: UUID = Field(
        default_factory=uuid4,
        description="Unique chunk identifier."
    )

    document_id: UUID = Field(
        ...,
        description="Parent document ID."
    )

    chunk_index: int = Field(
        ...,
        ge=0,
        description="Sequential chunk number."
    )

    content: str = Field(
        ...,
        min_length=1,
        description="Chunk text."
    )

    source_title: str | None = Field(
        default=None,
        description="Title of the source document, used in citations.",
    )

    page_number: int | None = Field(
        default=None,
        ge=1,
        description="First PDF page the chunk covers."
    )

    page_end: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Last PDF page the chunk covers. Equal to page_number when the "
            "chunk sits on a single page."
        ),
    )

    section: str | None = Field(
        default=None,
        description="Section path, e.g. \"PRINCIPLE 1 > Screening tests\"."
    )

    context: str | None = Field(
        default=None,
        description=(
            "Short header (document title and section path) prepended to "
            "the content when indexing, so a chunk that never names its "
            "topic can still be found by it. Not shown to the LLM."
        ),
    )

    parent_id: UUID | None = Field(
        default=None,
        description=(
            "The larger parent passage this chunk belongs to, for "
            "parent-child retrieval."
        ),
    )

    token_count: int = Field(
        default=0,
        ge=0,
        description=(
            "Number of tokens in `content`, measured with the embedding "
            "model's tokenizer (special tokens excluded)."
        ),
    )

    @property
    def index_text(self) -> str:
        """
        Text the retrievers index: context header plus content.
        """
        if self.context:
            return f"{self.context}\n{self.content}"
        return self.content

    @model_validator(mode="after")
    def _check_pages(self) -> Chunk:
        if self.page_end is not None:
            if self.page_number is None:
                raise ValueError("page_end requires page_number.")
            if self.page_end < self.page_number:
                raise ValueError("page_end must be >= page_number.")
        return self


class EmbeddedChunk(BaseModel):
    """
    Represents a chunk together with its embedding vector.
    """

    model_config = ConfigDict(extra="forbid")

    chunk: Chunk = Field(
        ...,
        description="Original chunk."
    )

    embedding: list[float] = Field(
        ...,
        min_length=1,
        description="Dense vector representation of the chunk."
    )


class IngestedDocument(BaseModel):
    """
    Result of ingesting one file: the parsed document, a hash of the
    file's bytes, and its embedded chunks.
    """

    model_config = ConfigDict(extra="forbid")

    document: Document
    sha256: str = Field(
        ...,
        min_length=64,
        max_length=64,
        description="SHA-256 of the source file's bytes.",
    )
    page_count: int = Field(..., ge=0, description="Pages in the source file.")
    embedded_chunks: list[EmbeddedChunk] = Field(default_factory=list)
    parents: list[Chunk] = Field(
        default_factory=list,
        description="Parent passages (not indexed), when the chunker makes them.",
    )
