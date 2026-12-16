from unittest.mock import Mock

import pytest

from app.retrieval.dense.exceptions import DenseRetrievalError
from app.retrieval.dense.faiss import FAISSDenseRetriever
from app.schemas.document import (
    Chunk,
    Document,
    DocumentMetadata,
    EmbeddedChunk,
)
from app.schemas.retrieval import RetrieverType


@pytest.fixture
def embedded_chunks() -> list[EmbeddedChunk]:
    document = Document(
        metadata=DocumentMetadata(
            title="Test Document",
            source="test.pdf",
        ),
        content="Sample document.",
        word_count=2,
    )

    chunks = [
        Chunk(
            document_id=document.document_id,
            chunk_index=0,
            content="Diabetes is a chronic disease.",
            token_count=5,
        ),
        Chunk(
            document_id=document.document_id,
            chunk_index=1,
            content="Insulin regulates blood glucose.",
            token_count=5,
        ),
    ]

    return [
        EmbeddedChunk(
            chunk=chunks[0],
            embedding=[0.1, 0.2, 0.3, 0.4],
        ),
        EmbeddedChunk(
            chunk=chunks[1],
            embedding=[0.2, 0.3, 0.4, 0.5],
        ),
    ]


def test_build_index(embedded_chunks: list[EmbeddedChunk]) -> None:
    retriever = FAISSDenseRetriever()

    retriever.build(embedded_chunks)

    assert retriever._index is not None
    assert len(retriever._chunks) == 2


def test_build_empty_index() -> None:
    retriever = FAISSDenseRetriever()

    with pytest.raises(DenseRetrievalError):
        retriever.build([])


def test_search_returns_results(
    embedded_chunks: list[EmbeddedChunk],
) -> None:
    retriever = FAISSDenseRetriever()

    retriever.build(embedded_chunks)

    results = retriever.search(
        query_embedding=[0.1, 0.2, 0.3, 0.4],
        top_k=2,
    )

    assert len(results) == 2


def test_search_before_build_raises_error() -> None:
    retriever = FAISSDenseRetriever()

    with pytest.raises(DenseRetrievalError):
        retriever.search(
            query_embedding=[0.1, 0.2, 0.3, 0.4],
        )


def test_top_k_respected(
    embedded_chunks: list[EmbeddedChunk],
) -> None:
    retriever = FAISSDenseRetriever()

    retriever.build(embedded_chunks)

    results = retriever.search(
        query_embedding=[0.1, 0.2, 0.3, 0.4],
        top_k=1,
    )

    assert len(results) == 1


def test_retriever_type_is_dense(
    embedded_chunks: list[EmbeddedChunk],
) -> None:
    retriever = FAISSDenseRetriever()

    retriever.build(embedded_chunks)

    results = retriever.search(
        query_embedding=[0.1, 0.2, 0.3, 0.4],
    )

    assert all(
        result.retriever == RetrieverType.DENSE
        for result in results
    )


def test_metadata_preserved(
    embedded_chunks: list[EmbeddedChunk],
) -> None:
    retriever = FAISSDenseRetriever()

    retriever.build(embedded_chunks)

    results = retriever.search(
        query_embedding=[0.1, 0.2, 0.3, 0.4],
    )

    assert (
        results[0].chunk.document_id
        == embedded_chunks[0].chunk.document_id
    )


def test_search_failure(
    monkeypatch,
    embedded_chunks: list[EmbeddedChunk],
) -> None:
    retriever = FAISSDenseRetriever()

    retriever.build(embedded_chunks)

    broken_index = Mock()
    broken_index.search.side_effect = RuntimeError("boom")

    monkeypatch.setattr(
        retriever,
        "_index",
        broken_index,
    )

    with pytest.raises(DenseRetrievalError):
        retriever.search(
            query_embedding=[0.1, 0.2, 0.3, 0.4],
        )

def make_embedded(vectors: list[list[float]]) -> list[EmbeddedChunk]:
    document_id = "00000000-0000-0000-0000-000000000001"
    return [
        EmbeddedChunk(
            chunk=Chunk(
                document_id=document_id,
                chunk_index=i,
                content=f"chunk {i}",
            ),
            embedding=vector,
        )
        for i, vector in enumerate(vectors)
    ]


def test_negative_similarity_does_not_crash() -> None:
    # Regression: retrieval_score used to require >= 0, so any hit with
    # negative cosine similarity raised a ValidationError inside search().
    retriever = FAISSDenseRetriever()
    retriever.build(make_embedded([[1.0, 0.0], [-1.0, 0.0]]))

    results = retriever.search(query_embedding=[1.0, 0.0], top_k=2)

    assert [r.chunk.chunk_index for r in results] == [0, 1]
    assert results[1].retrieval_score == pytest.approx(-1.0)


def test_save_and_load_round_trip(tmp_path) -> None:
    embedded = make_embedded([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    original = FAISSDenseRetriever()
    original.build(embedded)
    original.save(tmp_path)

    restored = FAISSDenseRetriever()
    restored.load(tmp_path, [e.chunk for e in embedded])

    query = [0.1, 0.9, 0.2]
    before = original.search(query_embedding=query, top_k=3)
    after = restored.search(query_embedding=query, top_k=3)

    assert [r.chunk.chunk_id for r in after] == [r.chunk.chunk_id for r in before]
    assert [r.retrieval_score for r in after] == pytest.approx(
        [r.retrieval_score for r in before]
    )


def test_load_rejects_chunk_count_mismatch(tmp_path) -> None:
    embedded = make_embedded([[1.0, 0.0], [0.0, 1.0]])
    retriever = FAISSDenseRetriever()
    retriever.build(embedded)
    retriever.save(tmp_path)

    with pytest.raises(DenseRetrievalError, match="2 vectors"):
        FAISSDenseRetriever().load(tmp_path, [embedded[0].chunk])


def test_load_missing_index_raises(tmp_path) -> None:
    with pytest.raises(DenseRetrievalError, match="not found"):
        FAISSDenseRetriever().load(tmp_path, [])


def test_save_before_build_raises(tmp_path) -> None:
    with pytest.raises(DenseRetrievalError):
        FAISSDenseRetriever().save(tmp_path)
