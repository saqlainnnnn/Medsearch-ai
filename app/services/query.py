from __future__ import annotations

import time

from langgraph.graph.state import CompiledStateGraph

from app.schemas.api import QueryRequest, QueryResponse
from app.schemas.index import IndexManifest
from app.schemas.retrieval import SearchQuery


class QueryService:
    """
    Answers one question end to end: the LangGraph workflow (search,
    then grounded generation) plus response shaping for the API.
    """

    def __init__(
        self,
        graph: CompiledStateGraph,
        manifest: IndexManifest | None = None,
    ) -> None:
        self._graph = graph
        self._manifest = manifest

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

        state = self._graph.invoke(
            {
                "query": SearchQuery(query=request.question, top_k=request.top_k),
                "retrieval_result": None,
                "answer": None,
            }
        )
        answer = state["answer"]
        retrieval = state["retrieval_result"]

        if not request.include_sources:
            answer = answer.model_copy(update={"citations": []})
            retrieval = retrieval.model_copy(update={"retrieved_chunks": []})

        return QueryResponse(
            question=request.question,
            answer=answer,
            retrieval_result=retrieval,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
