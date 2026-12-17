from unittest.mock import Mock

import pytest

from app.retrieval.sparse.bm25 import BM25Retriever
from app.retrieval.sparse.exceptions import SparseRetrievalError
from app.schemas.document import (
    Chunk,
    Document,
    DocumentMetadata,
)
from app.schemas.retrieval import RetrieverType


@pytest.fixture
def chunks() -> list[Chunk]:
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


def test_build_index(chunks: list[Chunk]) -> None:
    retriever = BM25Retriever()

    retriever.build(chunks)

    assert retriever._bm25 is not None
    assert len(retriever._chunks) == 2


def test_build_empty_index() -> None:
    retriever = BM25Retriever()

    with pytest.raises(SparseRetrievalError):
        retriever.build([])


def test_search_returns_results(
    chunks: list[Chunk],
) -> None:
    retriever = BM25Retriever()

    retriever.build(chunks)

    results = retriever.search(
        query="diabetes",
        top_k=2,
    )

    assert len(results) == 2


def test_search_before_build_raises_error() -> None:
    retriever = BM25Retriever()

    with pytest.raises(SparseRetrievalError):
        retriever.search("diabetes")


def test_top_k_respected(
    chunks: list[Chunk],
) -> None:
    retriever = BM25Retriever()

    retriever.build(chunks)

    results = retriever.search(
        query="diabetes",
        top_k=1,
    )

    assert len(results) == 1


def test_retriever_type_is_bm25(
    chunks: list[Chunk],
) -> None:
    retriever = BM25Retriever()

    retriever.build(chunks)

    results = retriever.search("diabetes")

    assert all(
        result.retriever == RetrieverType.BM25
        for result in results
    )


def test_metadata_preserved(
    chunks: list[Chunk],
) -> None:
    retriever = BM25Retriever()

    retriever.build(chunks)

    results = retriever.search("diabetes")

    assert (
        results[0].chunk.document_id
        == chunks[0].document_id
    )


def test_search_failure(
    monkeypatch,
    chunks: list[Chunk],
) -> None:
    retriever = BM25Retriever()

    retriever.build(chunks)

    broken_bm25 = Mock()
    broken_bm25.get_scores.side_effect = RuntimeError("boom")

    monkeypatch.setattr(
        retriever,
        "_bm25",
        broken_bm25,
    )

    with pytest.raises(SparseRetrievalError):
        retriever.search("diabetes")

def test_save_and_load_round_trip(tmp_path, chunks: list[Chunk]) -> None:
    original = BM25Retriever(k1=1.2, b=0.6)
    original.build(chunks)
    original.save(tmp_path)

    restored = BM25Retriever()
    restored.load(tmp_path, chunks)

    before = original.search("insulin glucose", top_k=2)
    after = restored.search("insulin glucose", top_k=2)

    assert [r.chunk.chunk_id for r in after] == [r.chunk.chunk_id for r in before]
    assert [r.retrieval_score for r in after] == [r.retrieval_score for r in before]
    assert (restored._k1, restored._b) == (1.2, 0.6)


def test_index_saved_with_older_tokenizer_loads_with_current_one(tmp_path, chunks: list[Chunk], caplog) -> None:
    import json

    retriever = BM25Retriever()
    retriever.build(chunks)
    retriever.save(tmp_path)

    config_path = tmp_path / "bm25.json"
    config = json.loads(config_path.read_text())
    config["tokenizer"] = "lower-whitespace-v1"
    config_path.write_text(json.dumps(config))

    restored = BM25Retriever()
    with caplog.at_level("INFO"):
        restored.load(tmp_path, chunks)

    assert "lower-whitespace-v1" in caplog.text
    assert restored.search("diabetes,", top_k=1)[0].chunk.chunk_index == 0


def test_tokenizer_is_injectable(chunks: list[Chunk]) -> None:
    retriever = BM25Retriever(tokenizer=lambda t: t.lower().split(), tokenizer_version="ws")
    retriever.build(chunks)

    assert retriever.tokenizer_version == "ws"
    assert retriever._config()["tokenizer"] == "ws"


def test_punctuation_and_inflection_no_longer_block_matches() -> None:
    # BM25 IDF is zero for a term in half of a two-document corpus, so
    # this needs a few more documents than the shared fixture.
    texts = [
        "Diabetes is a chronic disease.",
        "Insulin regulates blood glucose.",
        "Retinal examinations detect retinopathy early.",
        "Statins lower cardiovascular risk.",
    ]
    corpus = [
        Chunk(document_id="00000000-0000-0000-0000-000000000001", chunk_index=i, content=t, token_count=5)
        for i, t in enumerate(texts)
    ]
    retriever = BM25Retriever()
    retriever.build(corpus)

    # "disease." in the chunk vs "diseases?" in the query; "regulating" vs "regulates".
    assert retriever.search("Which chronic diseases?", top_k=1)[0].chunk.chunk_index == 0
    assert retriever.search("What is regulating glucose?", top_k=1)[0].chunk.chunk_index == 1
    assert retriever.search("retinal examination", top_k=1)[0].chunk.chunk_index == 2


def test_load_missing_config_raises(tmp_path, chunks: list[Chunk]) -> None:
    with pytest.raises(SparseRetrievalError, match="not found"):
        BM25Retriever().load(tmp_path, chunks)


def test_context_header_is_searchable_but_not_returned_as_content() -> None:
    from app.retrieval.sparse.bm25 import BM25Retriever
    from app.schemas.document import Chunk

    doc = "00000000-0000-0000-0000-000000000001"
    chunks = [
        Chunk(document_id=doc, chunk_index=0, content="Repeat every three years.", context="Guide > Screening"),
        Chunk(document_id=doc, chunk_index=1, content="Metformin is first line.", context="Guide > Treatment"),
        Chunk(document_id=doc, chunk_index=2, content="Insulin dosing varies.", context="Guide > Insulin"),
    ]
    retriever = BM25Retriever()
    retriever.build(chunks)

    top = retriever.search(query="screening", top_k=1)[0]

    assert top.chunk.content == "Repeat every three years."
