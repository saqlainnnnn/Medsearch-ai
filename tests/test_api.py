from contextlib import contextmanager
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.llm.exceptions import LLMError, LLMQuotaExceededError
from app.main import create_app
from app.observability.metrics import Metrics
from app.observability.tracing import NoopTracer, get_tracer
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
def client_for(factory, *, metrics: Metrics | None = None, tracer=None, **kwargs):
    # A fresh registry and an explicit tracer, so tests never share
    # counters or pick up Langfuse keys from a developer's .env.
    app = create_app(factory, metrics=metrics or Metrics(), tracer=tracer or NoopTracer(), **kwargs)
    with TestClient(app) as client:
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


# -----------------------------
# Observability
# -----------------------------


def test_request_id_is_generated_or_propagated(graph: Mock) -> None:
    with client_for(lambda: QueryService(graph, manifest())) as client:
        generated = client.get("/health").headers["X-Request-ID"]
        propagated = client.get("/health", headers={"X-Request-ID": "gw-7"}).headers["X-Request-ID"]
        replaced = client.get("/health", headers={"X-Request-ID": "has space"}).headers["X-Request-ID"]

    assert len(generated) == 32
    assert propagated == "gw-7"
    assert replaced != "has space"


def test_metrics_endpoint_uses_route_templates(graph: Mock) -> None:
    with client_for(lambda: QueryService(graph, manifest())) as client:
        client.post("/query", json={"question": "First-line drug?"})
        client.get("/no/such/path?email=a@b.co")
        body = client.get("/metrics").text

    assert 'medsearch_http_requests_total{method="POST",route="/query",status="200"} 1.0' in body
    assert 'route="unmatched",status="404"' in body
    assert "a@b.co" not in body and "/no/such" not in body
    assert 'medsearch_index_info{chunker="SectionAwareChunker",embedding_model="bge",version="v1"} 1.0' in body
    assert 'medsearch_index_chunks 10.0' in body


def test_metrics_can_be_disabled(graph: Mock) -> None:
    with client_for(lambda: QueryService(graph, manifest()), metrics_enabled=False) as client:
        assert client.get("/metrics").status_code == 404


def test_query_is_one_trace_with_request_id(graph: Mock) -> None:
    from tests.observability.fakes import RecordingTracer

    tracer, metrics = RecordingTracer(), Metrics()
    with client_for(lambda: QueryService(graph, manifest(), metrics=metrics), tracer=tracer, metrics=metrics) as client:
        assert get_tracer() is tracer  # installed for the app's lifetime
        response = client.post("/query", json={"question": "First-line drug?"}, headers={"X-Request-ID": "r-1"})

    (trace,) = tracer.traces
    assert trace.name == "query" and trace.tags == ["api", "mode:default"]
    assert trace.input == {"question": "First-line drug?", "top_k": None}
    assert trace.metadata == {"request_id": "r-1", "mode": "default", "index_version": "v1"}
    assert trace.output["grounded"] is True and trace.output["citations"] == [1]
    assert response.headers["X-Request-ID"] == "r-1"
    assert tracer.flushed == 1  # flushed at shutdown
    assert get_tracer() is not tracer  # and uninstalled
    assert 'medsearch_answers_total{grounded="true"} 1.0' in metrics.render().decode()


def test_failed_query_marks_the_trace(graph: Mock) -> None:
    from tests.observability.fakes import RecordingTracer

    graph.invoke.side_effect = LLMError("boom")
    tracer = RecordingTracer()
    with client_for(lambda: QueryService(graph, manifest()), tracer=tracer) as client:
        assert client.post("/query", json={"question": "q?"}).status_code == 502

    assert "boom" in tracer.traces[0].error


# -----------------------------
# Retrieval modes, search, documents, UI
# -----------------------------


def moded_service(graph: Mock) -> QueryService:
    from app.services.query import ModeHandle

    def search_fn(query: SearchQuery) -> RetrievalResult:
        return graph.invoke({"query": query})["retrieval_result"]

    modes = {
        "bm25": ModeHandle("BM25 only", search_fn, graph),
        "hybrid_rerank": ModeHandle("Hybrid + rerank", search_fn, graph),
    }
    return QueryService(graph, manifest(), modes=modes, default_mode="hybrid_rerank")


def test_modes_lists_default(graph: Mock) -> None:
    with client_for(lambda: moded_service(graph)) as client:
        modes = client.get("/modes").json()

    assert [m["name"] for m in modes] == ["bm25", "hybrid_rerank"]
    assert [m["default"] for m in modes] == [False, True]


def test_query_reports_mode_and_stage_timings(graph: Mock) -> None:
    from app.core.timing import timed

    original = graph.invoke.side_effect

    def invoke(state):
        with timed("rerank"):
            pass
        return original(state)

    graph.invoke.side_effect = invoke
    with client_for(lambda: moded_service(graph)) as client:
        body = client.post("/query", json={"question": "First-line drug?", "mode": "bm25"}).json()

    assert body["mode"] == "bm25"
    assert set(body["stages_ms"]) == {"rerank"}


def test_search_is_retrieval_only(graph: Mock) -> None:
    with client_for(lambda: moded_service(graph)) as client:
        body = client.post("/search", json={"question": "First-line drug?", "mode": "bm25"}).json()

    assert body["mode"] == "bm25"
    assert body["results"][0]["chunk"]["page_number"] == 4
    assert "latency_ms" in body and "stages_ms" in body


@pytest.mark.parametrize("path", ["/query", "/search"])
def test_unknown_mode_is_400(graph: Mock, path: str) -> None:
    with client_for(lambda: moded_service(graph)) as client:
        response = client.post(path, json={"question": "q?", "mode": "nope"})

    assert response.status_code == 400
    assert "bm25" in response.json()["detail"]


def test_search_without_modes_is_400(graph: Mock) -> None:
    with client_for(lambda: QueryService(graph, manifest())) as client:
        assert client.post("/search", json={"question": "q?"}).status_code == 400


def test_ui_and_api_info_are_served(graph: Mock) -> None:
    with client_for(lambda: QueryService(graph, manifest())) as client:
        ui = client.get("/")
        js = client.get("/static/app.js")
        info = client.get("/api").json()

    assert ui.status_code == 200 and "MedSearch AI" in ui.text
    assert js.status_code == 200
    assert info["project"] == "MedSearch AI"


def test_eval_summary_404_without_file(graph: Mock, monkeypatch, tmp_path) -> None:
    from app.config.settings import settings

    monkeypatch.setattr(settings, "eval_summary_path", str(tmp_path / "missing.json"))
    with client_for(lambda: QueryService(graph, manifest())) as client:
        assert client.get("/eval/summary").status_code == 404

    (tmp_path / "s.json").write_text('{"variants": []}')
    monkeypatch.setattr(settings, "eval_summary_path", str(tmp_path / "s.json"))
    with client_for(lambda: QueryService(graph, manifest())) as client:
        assert client.get("/eval/summary").json() == {"variants": []}


def test_documents_without_index_is_503(graph: Mock) -> None:
    def broken():
        raise RuntimeError("no index")

    with client_for(broken) as client:
        assert client.get("/documents").status_code == 503
