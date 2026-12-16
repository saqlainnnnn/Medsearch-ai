from contextlib import contextmanager
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.llm.exceptions import LLMError, LLMQuotaExceededError
from app.main import create_app
from app.schemas.api import Citation, MedicalAnswer, QueryRequest
from app.schemas.document import Chunk
from app.schemas.index import ChunkerConfig, IndexManifest
from app.schemas.retrieval import RetrievalResult, RetrievedChunk, RetrieverType, SearchQuery
from app.services.query import QueryService

DOC_ID = "00000000-0000-0000-0000-000000000001"


def graph_returning(answer_text: str = "Metformin is first-line [1].") -> Mock:
    chunk = Chunk(document_id=DOC_ID, chunk_index=0, content="Metformin...", source_title="Guide", page_number=4)

    def invoke(state):
        query: SearchQuery = state["query"]
        retrieval = RetrievalResult(
            query=query,
            retrieved_chunks=[RetrievedChunk(chunk=chunk, retrieval_score=0.9, rank=1, retriever=RetrieverType.HYBRID)],
            retriever=RetrieverType.HYBRID,
            latency_ms=3.0,
        )
        answer = MedicalAnswer(
            answer=answer_text,
            citations=[Citation(context_index=1, chunk_id=chunk.chunk_id, source_title="Guide", page_number=4)],
        )
        return {"query": query, "retrieval_result": retrieval, "answer": answer}

    graph = Mock()
    graph.invoke.side_effect = invoke
    return graph


def manifest() -> IndexManifest:
    return IndexManifest(
        version="v1",
        embedding_model="bge",
        embedding_dimension=384,
        chunker=ChunkerConfig(name="SectionAwareChunker", chunk_size=256, chunk_overlap=32),
        chunk_count=10,
    )


@contextmanager
def client_for(factory):
    with TestClient(create_app(factory)) as client:
        yield client


@pytest.fixture
def graph() -> Mock:
    return graph_returning()


@pytest.fixture
def client(graph):
    with client_for(lambda: QueryService(graph, manifest())) as c:
        yield c


def test_query_returns_answer_with_citations(client, graph) -> None:
    response = client.post("/query", json={"question": "What is first-line therapy?"})

    assert response.status_code == 200
    body = response.json()
    assert body["question"] == "What is first-line therapy?"
    assert body["answer"]["answer"] == "Metformin is first-line [1]."
    assert body["answer"]["citations"][0]["page_number"] == 4
    assert body["retrieval_result"]["retrieved_chunks"][0]["chunk"]["source_title"] == "Guide"
    assert body["latency_ms"] >= 0
    sent = graph.invoke.call_args.args[0]["query"]
    assert sent.query == "What is first-line therapy?"
    assert sent.top_k is None


def test_top_k_is_passed_to_search(client, graph) -> None:
    client.post("/query", json={"question": "q", "top_k": 3})

    assert graph.invoke.call_args.args[0]["query"].top_k == 3


def test_include_sources_false_strips_sources(client) -> None:
    body = client.post("/query", json={"question": "q", "include_sources": False}).json()

    assert body["answer"]["citations"] == []
    assert body["retrieval_result"]["retrieved_chunks"] == []


@pytest.mark.parametrize(
    "payload",
    [{}, {"question": ""}, {"question": "q", "top_k": 0}, {"question": "q", "top_k": 21},
     {"question": "x" * 2001}, {"question": "q", "extra": 1}],
)
def test_invalid_requests_are_422(client, payload) -> None:
    assert client.post("/query", json=payload).status_code == 422


def test_quota_exhaustion_is_503_with_retry_after(graph) -> None:
    graph.invoke.side_effect = LLMQuotaExceededError("quota", retry_after_seconds=120.4)
    with client_for(lambda: QueryService(graph)) as client:
        response = client.post("/query", json={"question": "q"})

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "121"


def test_llm_failure_is_502_without_internals(graph) -> None:
    graph.invoke.side_effect = LLMError("provider down")
    with client_for(lambda: QueryService(graph)) as client:
        response = client.post("/query", json={"question": "q"})

    assert response.status_code == 502
    assert "provider down" not in response.text


def test_health_reports_index(client) -> None:
    body = client.get("/health").json()

    assert body["ready"] is True
    assert body["index"]["version"] == "v1"
    assert body["index"]["chunks"] == 10


def test_failed_startup_keeps_health_and_503s_query() -> None:
    def broken():
        raise RuntimeError("No PDF files found")

    with client_for(broken) as client:
        health = client.get("/health").json()
        response = client.post("/query", json={"question": "q"})

    assert health["ready"] is False
    assert "No PDF files found" in health["error"]
    assert response.status_code == 503


def test_query_service_without_sources_keeps_answer_text() -> None:
    service = QueryService(graph_returning("Answer [1]."))

    response = service.answer(QueryRequest(question="q", include_sources=False))

    assert response.answer.answer == "Answer [1]."
    assert response.answer.citations == []
