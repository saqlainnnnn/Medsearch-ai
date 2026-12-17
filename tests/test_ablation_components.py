"""
Tests for the pieces that make retrieval ablations possible: the
identity reranker, single-signal retrievers and stage timing.
"""

import time
from unittest.mock import Mock

from app.core.timing import record_stages, timed
from app.retrieval.reranker.identity import IdentityReranker
from app.retrieval.single import DenseOnlyRetriever, SparseOnlyRetriever
from app.schemas.document import Chunk
from app.schemas.retrieval import RetrievedChunk, RetrieverType

DOC_ID = "00000000-0000-0000-0000-000000000001"


def retrieved(index: int, rank: int) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(document_id=DOC_ID, chunk_index=index, content=f"c{index}", token_count=1),
        retrieval_score=1.0 / rank,
        rank=rank,
        retriever=RetrieverType.HYBRID,
    )


def test_identity_reranker_keeps_order_and_truncates() -> None:
    chunks = [retrieved(7, 1), retrieved(3, 2), retrieved(5, 3)]

    result = IdentityReranker().rerank("q", chunks, top_k=2)

    assert [c.chunk.chunk_index for c in result] == [7, 3]
    assert [c.rank for c in result] == [1, 2]


def test_identity_reranker_without_top_k_keeps_all() -> None:
    chunks = [retrieved(i, i + 1) for i in range(4)]

    assert len(IdentityReranker().rerank("q", chunks)) == 4


def test_dense_only_uses_embedding_and_records_stage() -> None:
    dense = Mock()
    dense.search.return_value = ["hit"]
    retriever = DenseOnlyRetriever(dense)

    with record_stages() as stages:
        result = retriever.search("text", [0.1, 0.2], top_k=4)

    assert result == ["hit"]
    dense.search.assert_called_once_with(query_embedding=[0.1, 0.2], top_k=4)
    assert retriever.retriever_type == RetrieverType.DENSE
    assert list(stages) == ["dense"]


def test_sparse_only_uses_text_and_records_stage() -> None:
    sparse = Mock()
    sparse.search.return_value = ["hit"]
    retriever = SparseOnlyRetriever(sparse)

    with record_stages() as stages:
        result = retriever.search("text", [0.1], top_k=4)

    assert result == ["hit"]
    sparse.search.assert_called_once_with(query="text", top_k=4)
    assert retriever.retriever_type == RetrieverType.BM25
    assert list(stages) == ["bm25"]


def test_timed_records_only_inside_recorder() -> None:
    with timed("outside"):
        pass

    with record_stages() as stages:
        with timed("a"):
            time.sleep(0.01)
        with timed("a"):
            pass
        with timed("b"):
            pass

    assert set(stages) == {"a", "b"}
    assert len(stages["a"]) == 2
    assert stages["a"][0] >= 10


def test_timed_records_even_when_block_raises() -> None:
    with record_stages() as stages:
        try:
            with timed("boom"):
                raise RuntimeError
        except RuntimeError:
            pass

    assert len(stages["boom"]) == 1


def test_recorders_do_not_leak_between_blocks() -> None:
    with record_stages() as first:
        with timed("x"):
            pass
    with record_stages() as second:
        pass

    assert "x" in first
    assert second == {}
