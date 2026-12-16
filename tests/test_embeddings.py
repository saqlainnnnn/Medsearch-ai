from unittest.mock import Mock

import pytest

from app.chunking.base import TokenCounter
from app.embeddings.embedder import BGE_QUERY_INSTRUCTION, SentenceTransformerEmbedder
from app.embeddings.exceptions import EmbeddingError
from app.schemas.document import (
    Chunk,
    Document,
    DocumentMetadata,
    EmbeddedChunk,
)


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    document = Document(
        metadata=DocumentMetadata(
            title="Test Document",
            source="test.pdf",
        ),
        content="Sample document.",
        word_count=2,
    )

    return [
        Chunk(
            document_id=document.document_id,
            chunk_index=0,
            content="This is the first chunk.",
            token_count=5,
        ),
        Chunk(
            document_id=document.document_id,
            chunk_index=1,
            content="This is the second chunk.",
            token_count=5,
        ),
    ]


def embedder_with_mock_model(model: Mock) -> SentenceTransformerEmbedder:
    """Embedder whose model is a mock, without loading weights."""
    embedder = SentenceTransformerEmbedder.__new__(SentenceTransformerEmbedder)
    embedder._model_name = "mock-model"
    embedder._query_instruction = BGE_QUERY_INSTRUCTION
    embedder._model = model
    return embedder


@pytest.fixture(scope="module")
def real_embedder() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder()


# -----------------------------
# Unit tests (no model download)
# -----------------------------

def test_model_loading_error(monkeypatch) -> None:
    def broken_loader(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "app.embeddings.embedder.SentenceTransformer",
        broken_loader,
    )

    with pytest.raises(EmbeddingError):
        SentenceTransformerEmbedder()


def test_embedding_generation_error(sample_chunks: list[Chunk]) -> None:
    model = Mock()
    model.encode.side_effect = RuntimeError("boom")

    with pytest.raises(EmbeddingError):
        embedder_with_mock_model(model).embed(sample_chunks)


def test_count_tokens_excludes_special_tokens() -> None:
    model = Mock()
    model.tokenizer.encode.return_value = [11, 12, 13]

    embedder = embedder_with_mock_model(model)

    assert embedder.count_tokens("three word text") == 3
    model.tokenizer.encode.assert_called_once_with(
        "three word text",
        add_special_tokens=False,
        verbose=False,
    )


def test_count_tokens_error_is_wrapped() -> None:
    model = Mock()
    model.tokenizer.encode.side_effect = RuntimeError("boom")

    with pytest.raises(EmbeddingError):
        embedder_with_mock_model(model).count_tokens("text")


def test_query_gets_instruction_prefix() -> None:
    import numpy as np

    model = Mock()
    model.encode.return_value = np.array([0.1, 0.2])

    embedder_with_mock_model(model).embed_query("insulin dose")

    assert model.encode.call_args.args[0] == f"{BGE_QUERY_INSTRUCTION}insulin dose"


def test_embedder_is_a_token_counter() -> None:
    embedder = embedder_with_mock_model(Mock())

    assert isinstance(embedder, TokenCounter)
    assert embedder.tokenizer_name == "mock-model"


# -----------------------------
# Integration tests (real model)
# -----------------------------

@pytest.mark.integration
def test_embed_single_chunk(real_embedder, sample_chunks: list[Chunk]) -> None:
    embedded = real_embedder.embed([sample_chunks[0]])

    assert len(embedded) == 1
    assert isinstance(embedded[0], EmbeddedChunk)


@pytest.mark.integration
def test_embed_multiple_chunks(real_embedder, sample_chunks: list[Chunk]) -> None:
    embedded = real_embedder.embed(sample_chunks)

    assert len(embedded) == len(sample_chunks)


@pytest.mark.integration
def test_chunk_metadata_preserved(real_embedder, sample_chunks: list[Chunk]) -> None:
    embedded = real_embedder.embed(sample_chunks)

    for original, embedded_chunk in zip(
        sample_chunks,
        embedded,
        strict=True,
    ):
        assert embedded_chunk.chunk == original


@pytest.mark.integration
def test_embedding_is_list_of_floats(
    real_embedder,
    sample_chunks: list[Chunk],
) -> None:
    vector = real_embedder.embed([sample_chunks[0]])[0].embedding

    assert isinstance(vector, list)
    assert len(vector) > 0
    assert all(isinstance(x, float) for x in vector)


@pytest.mark.integration
def test_embedding_dimension_matches_property(
    real_embedder,
    sample_chunks: list[Chunk],
) -> None:
    embedded = real_embedder.embed(sample_chunks)

    for chunk in embedded:
        assert len(chunk.embedding) == real_embedder.dimension


@pytest.mark.integration
def test_count_tokens_uses_wordpiece(real_embedder) -> None:
    # Rare medical words split into several word pieces, so token count
    # exceeds word count. This is why chunk sizes are measured in tokens.
    text = "hyperglycemia nephropathy"

    assert real_embedder.count_tokens(text) > len(text.split())
