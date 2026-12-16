from __future__ import annotations

import time

from langgraph.graph.state import CompiledStateGraph

from app.observability.context import get_request_id
from app.observability.metrics import Metrics
from app.observability.tracing import get_tracer
from app.schemas.api import QueryRequest, QueryResponse
from app.schemas.index import IndexManifest
from app.schemas.retrieval import SearchQuery


class QueryService:
    """
    Answers one question end to end: the LangGraph workflow (search,
    then grounded generation) plus response shaping for the API.

    Each question is one trace ("query") tagged "api", carrying the
    request ID and index version; grounded/ungrounded answers are
    counted in metrics.
    """

    def __init__(
        self,
        graph: CompiledStateGraph,
        manifest: IndexManifest | None = None,
        *,
        metrics: Metrics | None = None,
    ) -> None:
        self._graph = graph
        self._manifest = manifest
        self._metrics = metrics

    @property
    def manifest(self) -> IndexManifest | None:
        """The index this service searches, for health reporting."""
        return self._manifest

    def answer(self, request: QueryRequest) -> QueryResponse:
        """
        Raises
        ------
        LLMError
            If generation fails (LLMQuotaExceededError when rate-limited).
        """
        started = time.perf_counter()

        with get_tracer().trace(
            "query",
            input={"question": request.question, "top_k": request.top_k},
            tags=["api"],
            metadata={
                "request_id": get_request_id(),
                "index_version": self._manifest.version if self._manifest else None,
            },
        ) as root:
            state = self._graph.invoke(
                {
                    "query": SearchQuery(query=request.question, top_k=request.top_k),
                    "retrieval_result": None,
                    "answer": None,
                }
            )
            answer = state["answer"]
            retrieval = state["retrieval_result"]
            root.update(
                output={
                    "answer": answer.answer,
                    "grounded": answer.grounded,
                    "citations": [c.context_index for c in answer.citations],
                }
            )

        if self._metrics is not None:
            self._metrics.observe_answer(answer.grounded)

        if not request.include_sources:
            answer = answer.model_copy(update={"citations": []})
            retrieval = retrieval.model_copy(update={"retrieved_chunks": []})

        return QueryResponse(
            question=request.question,
            answer=answer,
            retrieval_result=retrieval,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
