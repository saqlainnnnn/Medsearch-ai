from unittest.mock import Mock

import pytest

from app.schemas.document import Chunk
from app.schemas.retrieval import (
    RetrievalResult,
    RetrievedChunk,
    RetrieverType,
    SearchQuery,
)
from app.services.search import SearchService

DOC_ID = "00000000-0000-0000-0000-000000000001"


def make_retrieved(index: int, score: float = 0.5) -> RetrievedChunk:
    return RetrievedChunk(
        chunk=Chunk(
            document_id=DOC_ID,
            chunk_index=index,
            content=f"Chunk {index} about diabetes.",
            token_count=4,
        ),
        retrieval_score=score,
        rank=index + 1,
        retriever=RetrieverType.HYBRID,
    )


def pipeline_returning(chunks: list[RetrievedChunk], query: SearchQuery) -> Mock:
    pipeline = Mock()
    pipeline.retrieve.return_value = RetrievalResult(
        query=query,
        retrieved_chunks=chunks,
        retriever=RetrieverType.HYBRID,
        latency_ms=12.5,
    )
    return pipeline


def test_search_service_returns_reranked_results() -> None:
    query = SearchQuery(query="What is diabetes?")
    retrieved = make_retrieved(0, score=0.7)
    pipeline = pipeline_returning([retrieved], query)

    reranker = Mock()
    reranker.rerank.return_value = [
        retrieved.model_copy(update={"retrieval_score": 0.95, "rank": 1})
    ]

    service = SearchService(
        retrieval_pipeline=pipeline,
        reranker=reranker,
        candidate_k=10,
        final_k=5,
    )

    result = service.search(query)

    assert len(result.retrieved_chunks) == 1
    assert result.retrieved_chunks[0].retrieval_score == 0.95
    assert result.query == query
    assert result.retriever == RetrieverType.HYBRID
    assert result.latency_ms == 12.5


def test_retrieves_candidates_then_reranks_down_to_final_k() -> None:
    # The reranker must see more candidates than it returns; otherwise it
    # can only reorder and never changes which chunks reach the LLM.
    query = SearchQuery(query="diabetes")
    candidates = [make_retrieved(i) for i in range(30)]
    pipeline = pipeline_returning(candidates, query)

    reranker = Mock()
    reranker.rerank.return_value = candidates[:5]

    service = SearchService(
        retrieval_pipeline=pipeline,
        reranker=reranker,
        candidate_k=30,
        final_k=5,
    )

    service.search(query)

    pipeline.retrieve.assert_called_once_with(query, top_k=30)
    reranker.rerank.assert_called_once_with(
        query="diabetes",
        chunks=candidates,
        top_k=5,
    )


def test_defaults_come_from_settings(monkeypatch) -> None:
    from app.config.settings import settings

    monkeypatch.setattr(settings, "top_k", 40)
    monkeypatch.setattr(settings, "final_top_k", 4)

    query = SearchQuery(query="diabetes")
    pipeline = pipeline_returning([], query)
    reranker = Mock()
    reranker.rerank.return_value = []

    SearchService(retrieval_pipeline=pipeline, reranker=reranker).search(query)

    pipeline.retrieve.assert_called_once_with(query, top_k=40)
    assert reranker.rerank.call_args.kwargs["top_k"] == 4


def test_query_top_k_overrides_final_k() -> None:
    query = SearchQuery(query="diabetes", top_k=3)
    pipeline = pipeline_returning([], query)
    reranker = Mock()
    reranker.rerank.return_value = []

    service = SearchService(
        retrieval_pipeline=pipeline,
        reranker=reranker,
        candidate_k=30,
        final_k=5,
    )

    service.search(query)

    pipeline.retrieve.assert_called_once_with(query, top_k=30)
    assert reranker.rerank.call_args.kwargs["top_k"] == 3


def test_query_top_k_above_candidate_k_widens_candidates() -> None:
    query = SearchQuery(query="diabetes", top_k=50)
    pipeline = pipeline_returning([], query)
    reranker = Mock()
    reranker.rerank.return_value = []

    service = SearchService(
        retrieval_pipeline=pipeline,
        reranker=reranker,
        candidate_k=30,
        final_k=5,
    )

    service.search(query)

    pipeline.retrieve.assert_called_once_with(query, top_k=50)


def test_final_k_above_candidate_k_is_rejected() -> None:
    with pytest.raises(ValueError, match="final_k"):
        SearchService(
            retrieval_pipeline=Mock(),
            reranker=Mock(),
            candidate_k=5,
            final_k=10,
        )


def test_metadata_preserved_after_reranking() -> None:
    query = SearchQuery(query="covid")
    retrieved = make_retrieved(0)
    pipeline = pipeline_returning([retrieved], query)

    reranker = Mock()
    reranker.rerank.return_value = [retrieved]

    service = SearchService(
        retrieval_pipeline=pipeline,
        reranker=reranker,
        candidate_k=10,
        final_k=5,
    )

    result = service.search(query)

    assert result.query == query
    assert result.retriever == RetrieverType.HYBRID
    assert result.latency_ms == 12.5
