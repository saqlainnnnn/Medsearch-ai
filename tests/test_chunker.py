from unittest.mock import Mock

import pytest

from app.chunking.base import TokenCounter
from app.chunking.chunker import RecursiveChunker
from app.chunking.exceptions import ChunkingError
from app.ingestion.models import ParsedPage
from app.ingestion.parser import MedicalDocumentParser
from app.schemas.document import Chunk, Document, DocumentMetadata


@pytest.fixture
def sample_document() -> Document:
    return Document(
        metadata=DocumentMetadata(
            title="Test Document",
            source="test.pdf",
        ),
        content="This is a sample medical document used for testing the recursive chunker.",
        word_count=12,
    )


@pytest.fixture
def chunker(token_counter) -> RecursiveChunker:
    return RecursiveChunker(token_counter=token_counter)


def paged_document(page_texts: list[str], title: str = "Paged") -> Document:
    from pathlib import Path

    pages = [
        ParsedPage(page_number=i, text=text)
        for i, text in enumerate(page_texts, start=1)
    ]
    return MedicalDocumentParser().parse(pages, Path(f"{title}.pdf"))


def test_chunk_single_document(chunker, sample_document: Document) -> None:
    chunks = chunker.chunk(sample_document)

    assert isinstance(chunks, list)
    assert len(chunks) == 1
    assert isinstance(chunks[0], Chunk)


def test_chunk_multiple_chunks(token_counter) -> None:
    text = "Lorem ipsum dolor sit amet. " * 500

    document = Document(
        metadata=DocumentMetadata(
            title="Large Document",
            source="large.pdf",
        ),
        content=text,
        word_count=len(text.split()),
    )

    chunker = RecursiveChunker(
        token_counter=token_counter,
        chunk_size=100,
        chunk_overlap=20,
    )

    chunks = chunker.chunk(document)

    assert len(chunks) > 1


def test_chunk_size_is_measured_in_tokens(token_counter) -> None:
    # 2000 words: with a size of 100 tokens no chunk may exceed 100 words,
    # whatever its character length.
    text = " ".join(f"word{i}" for i in range(2000))
    document = Document(
        metadata=DocumentMetadata(title="T", source="t.pdf"),
        content=text,
    )

    chunker = RecursiveChunker(
        token_counter=token_counter,
        chunk_size=100,
        chunk_overlap=10,
    )

    chunks = chunker.chunk(document)

    assert all(chunk.token_count <= 100 for chunk in chunks)
    assert max(chunk.token_count for chunk in chunks) > 80  # chunks are filled
    assert all(
        chunk.token_count == token_counter.count_tokens(chunk.content)
        for chunk in chunks
    )


def test_overlap_must_be_smaller_than_size(token_counter) -> None:
    with pytest.raises(ValueError):
        RecursiveChunker(token_counter=token_counter, chunk_size=10, chunk_overlap=10)


def test_config_reports_token_units(chunker) -> None:
    config = chunker.config

    assert config.unit == "tokens"
    assert config.chunk_size == 256
    assert config.chunk_overlap == 32
    assert config.tokenizer == "whitespace-test"
    assert config.name == "RecursiveChunker"


def test_whitespace_counter_satisfies_protocol(token_counter) -> None:
    assert isinstance(token_counter, TokenCounter)


def test_document_id_preserved(chunker, sample_document: Document) -> None:
    chunks = chunker.chunk(sample_document)

    assert all(
        chunk.document_id == sample_document.document_id
        for chunk in chunks
    )


def test_chunk_indices_are_sequential(token_counter) -> None:
    text = "Hello world. " * 400

    document = Document(
        metadata=DocumentMetadata(
            title="Sequential",
            source="seq.pdf",
        ),
        content=text,
        word_count=len(text.split()),
    )

    chunker = RecursiveChunker(
        token_counter=token_counter,
        chunk_size=60,
        chunk_overlap=10,
    )

    chunks = chunker.chunk(document)

    assert [
        chunk.chunk_index for chunk in chunks
    ] == list(range(len(chunks)))


def test_token_count_is_positive(chunker, sample_document: Document) -> None:
    chunks = chunker.chunk(sample_document)

    assert all(
        chunk.token_count > 0
        for chunk in chunks
    )


def test_source_title_is_attached(chunker, sample_document: Document) -> None:
    chunks = chunker.chunk(sample_document)

    assert all(chunk.source_title == "Test Document" for chunk in chunks)


def test_page_is_none_without_page_spans(chunker, sample_document: Document) -> None:
    chunks = chunker.chunk(sample_document)

    assert all(
        chunk.page_number is None and chunk.page_end is None
        for chunk in chunks
    )


def test_single_page_chunks_get_their_page(token_counter) -> None:
    page_one = " ".join(f"alpha{i}" for i in range(50))
    page_two = " ".join(f"beta{i}" for i in range(50))
    document = paged_document([page_one, page_two])

    chunker = RecursiveChunker(
        token_counter=token_counter,
        chunk_size=50,
        chunk_overlap=0,
    )

    chunks = chunker.chunk(document)

    assert len(chunks) == 2
    assert (chunks[0].page_number, chunks[0].page_end) == (1, 1)
    assert (chunks[1].page_number, chunks[1].page_end) == (2, 2)
    assert "alpha0" in chunks[0].content
    assert "beta0" in chunks[1].content


def test_chunk_spanning_pages_records_page_range(token_counter) -> None:
    document = paged_document(
        ["Short first page.", "Short second page.", "Short third page."]
    )

    chunker = RecursiveChunker(token_counter=token_counter, chunk_size=100, chunk_overlap=0)

    chunks = chunker.chunk(document)

    assert len(chunks) == 1
    assert chunks[0].page_number == 1
    assert chunks[0].page_end == 3


def test_every_chunk_page_range_contains_its_text(token_counter) -> None:
    # Every chunk's text must appear on the pages its range claims.
    pages = [
        " ".join(f"p{page}w{i}" for i in range(37))
        for page in range(1, 8)
    ]
    document = paged_document(pages)

    chunker = RecursiveChunker(token_counter=token_counter, chunk_size=20, chunk_overlap=5)

    for chunk in chunker.chunk(document):
        covered = " ".join(pages[chunk.page_number - 1 : chunk.page_end])
        for word in chunk.content.split():
            assert word in covered, (word, chunk.page_number, chunk.page_end)


def test_overlapping_chunks_get_correct_pages(token_counter) -> None:
    # With heavy overlap, consecutive chunks share text; locating a chunk
    # must not jump to a later page or fall back to an earlier one.
    pages = [" ".join(f"x{page}_{i}" for i in range(30)) for page in range(1, 5)]
    document = paged_document(pages)

    chunker = RecursiveChunker(token_counter=token_counter, chunk_size=20, chunk_overlap=15)

    chunks = chunker.chunk(document)
    starts = [chunk.page_number for chunk in chunks]

    assert starts == sorted(starts)
    assert chunks[0].page_number == 1
    assert chunks[-1].page_end == 4


def test_chunking_error(monkeypatch, chunker, sample_document: Document) -> None:
    splitter = Mock()
    splitter.split_text.side_effect = RuntimeError("Boom")

    monkeypatch.setattr(chunker, "_splitter", splitter)

    with pytest.raises(ChunkingError):
        chunker.chunk(sample_document)


def test_chunk_not_found_in_content_raises(monkeypatch, chunker, sample_document) -> None:
    splitter = Mock()
    splitter.split_text.return_value = ["text that is not in the document"]

    monkeypatch.setattr(chunker, "_splitter", splitter)

    with pytest.raises(ChunkingError, match="not found"):
        chunker.chunk(sample_document)
