from unittest.mock import Mock

from app.retrieval.pipeline import RetrievalPipeline
from app.schemas.document import Chunk
from app.schemas.retrieval import (
    RetrievalResult,
    RetrievedChunk,
    RetrieverType,
    SearchQuery,
)


def test_pipeline_retrieves_results() -> None:
    embedder = Mock()
    hybrid = Mock(retriever_type=RetrieverType.HYBRID)

    embedder.embed_query.return_value = [0.1, 0.2, 0.3]

    chunk = Chunk(
        document_id="00000000-0000-0000-0000-000000000001",
        chunk_index=0,
        content="Diabetes is a chronic disease.",
        token_count=5,
    )

    hybrid.retriever_type = RetrieverType.HYBRID
    hybrid.search.return_value = [
        RetrievedChunk(
            chunk=chunk,
            retrieval_score=0.95,
            rank=1,
            retriever=RetrieverType.DENSE,
        )
    ]

    pipeline = RetrievalPipeline(
        embedder=embedder,
        retriever=hybrid,
    )

    query = SearchQuery(
        query="What is diabetes?",
    )

    result = pipeline.retrieve(query, top_k=5)

    assert isinstance(result, RetrievalResult)
    assert result.query == query
    assert len(result.retrieved_chunks) == 1
    assert result.retriever == RetrieverType.HYBRID


def test_embedder_called_once() -> None:
    embedder = Mock()
    hybrid = Mock(retriever_type=RetrieverType.HYBRID)

    embedder.embed_query.return_value = [0.1, 0.2]

    hybrid.search.return_value = []

    pipeline = RetrievalPipeline(embedder, hybrid)

    query = SearchQuery(query="diabetes")

    pipeline.retrieve(query, top_k=10)

    embedder.embed_query.assert_called_once_with(
        "diabetes"
    )


def test_hybrid_called_with_correct_arguments() -> None:
    embedder = Mock()
    hybrid = Mock(retriever_type=RetrieverType.HYBRID)

    embedder.embed_query.return_value = [0.3, 0.4]

    hybrid.search.return_value = []

    pipeline = RetrievalPipeline(embedder, hybrid)

    query = SearchQuery(
        query="insulin",
    )

    pipeline.retrieve(query, top_k=7)

    hybrid.search.assert_called_once_with(
        query="insulin",
        query_embedding=[0.3, 0.4],
        top_k=7,
    )


def test_latency_is_non_negative() -> None:
    embedder = Mock()
    hybrid = Mock(retriever_type=RetrieverType.HYBRID)

    embedder.embed_query.return_value = [0.1]
    hybrid.search.return_value = []

    pipeline = RetrievalPipeline(
        embedder=embedder,
        retriever=hybrid,
    )

    result = pipeline.retrieve(
        SearchQuery(query="covid"),
        top_k=3,
    )

    assert result.latency_ms >= 0.0

def test_result_reports_injected_retriever_type() -> None:
    embedder = Mock()
    embedder.embed_query.return_value = [0.1]
    dense_only = Mock(retriever_type=RetrieverType.DENSE)
    dense_only.search.return_value = []

    result = RetrievalPipeline(embedder, dense_only).retrieve(
        SearchQuery(query="q"), top_k=3
    )

    assert result.retriever == RetrieverType.DENSE


def test_with_retriever_shares_embedder() -> None:
    embedder = Mock()
    embedder.embed_query.return_value = [0.5]
    first = Mock(retriever_type=RetrieverType.HYBRID)
    second = Mock(retriever_type=RetrieverType.BM25)
    second.search.return_value = []

    pipeline = RetrievalPipeline(embedder, first).with_retriever(second)
    pipeline.retrieve(SearchQuery(query="q"), top_k=2)

    assert pipeline.retriever is second
    second.search.assert_called_once()
    first.search.assert_not_called()


def test_stage_timings_recorded_when_active() -> None:
    from app.core.timing import record_stages

    embedder = Mock()
    embedder.embed_query.return_value = [0.5]
    retriever = Mock(retriever_type=RetrieverType.HYBRID)
    retriever.search.return_value = []

    with record_stages() as stages:
        RetrievalPipeline(embedder, retriever).retrieve(SearchQuery(query="q"), top_k=2)

    assert len(stages["embed_query"]) == 1
