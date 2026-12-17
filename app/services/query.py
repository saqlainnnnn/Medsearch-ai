from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from app.core.timing import record_stages
from app.observability.context import get_request_id
from app.observability.metrics import Metrics
from app.observability.tracing import get_tracer
from app.schemas.api import (
    QueryRequest,
    QueryResponse,
    RetrievalMode,
    SearchRequest,
    SearchResponse,
)
from app.schemas.index import IndexManifest
from app.schemas.retrieval import RetrievalResult, SearchQuery

SearchFn = Callable[[SearchQuery], RetrievalResult]


class UnknownModeError(ValueError):
    """The request named a retrieval mode this server does not offer."""


@dataclass(frozen=True)
class ModeHandle:
    """
    One retrieval configuration: its search function (retrieval only)
    and the LangGraph workflow that answers with it.
    """

    description: str
    search: SearchFn
    graph: Any  # CompiledStateGraph


def _sum_stages(stages: Mapping[str, list[float]]) -> dict[str, float]:
    return {name: round(sum(values), 2) for name, values in stages.items()}


class QueryService:
    """
    Answers one question end to end: the LangGraph workflow (search,
    then grounded generation) plus response shaping for the API.

    Optional named retrieval modes (bm25, dense, hybrid, hybrid_rerank,
    hybrid_rerank_parent) let a request pick the configuration, and
    `search()` runs retrieval alone, without an LLM call. Every response
    carries per-stage timings.

    Each question is one trace ("query") tagged "api", carrying the
    request ID, mode and index version; grounded/ungrounded answers are
    counted in metrics.
    """

    def __init__(
        self,
        graph: Any,
        manifest: IndexManifest | None = None,
        *,
        metrics: Metrics | None = None,
        modes: Mapping[str, ModeHandle] | None = None,
        default_mode: str = "default",
    ) -> None:
        self._graph = graph
        self._manifest = manifest
        self._metrics = metrics
        self._modes = dict(modes or {})
        self._default_mode = default_mode

    @property
    def manifest(self) -> IndexManifest | None:
        """The index this service searches, for health reporting."""
        return self._manifest

    @property
    def default_mode(self) -> str:
        return self._default_mode

    def modes(self) -> list[RetrievalMode]:
        if not self._modes:
            return [RetrievalMode(name=self._default_mode, description="Production pipeline", default=True)]
        return [
            RetrievalMode(name=name, description=handle.description, default=name == self._default_mode)
            for name, handle in self._modes.items()
        ]

    def _resolve(self, mode: str | None) -> str:
        name = mode or self._default_mode
        if name != self._default_mode and name not in self._modes:
            available = sorted({self._default_mode, *self._modes})
            raise UnknownModeError(f"Unknown mode {name!r}; available: {', '.join(available)}")
        return name

    def answer(self, request: QueryRequest) -> QueryResponse:
        """
        Raises
        ------
        UnknownModeError
            If `request.mode` is not offered.
        LLMError
            If generation fails (LLMQuotaExceededError when rate-limited).
        """
        mode = self._resolve(request.mode)
        graph = self._modes[mode].graph if mode in self._modes else self._graph
        started = time.perf_counter()

        with get_tracer().trace(
            "query",
            input={"question": request.question, "top_k": request.top_k},
            tags=["api", f"mode:{mode}"],
            metadata={
                "request_id": get_request_id(),
                "mode": mode,
                "index_version": self._manifest.version if self._manifest else None,
            },
        ) as root, record_stages() as stages:
            state = graph.invoke(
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
            mode=mode,
            stages_ms=_sum_stages(stages),
        )

    def search(self, request: SearchRequest) -> SearchResponse:
        """
        Retrieval only, for inspecting and comparing modes.

        Raises
        ------
        UnknownModeError
            If the mode is not offered, or retrieval-only search was not
            configured.
        """
        mode = self._resolve(request.mode)
        handle = self._modes.get(mode)
        if handle is None:
            raise UnknownModeError("Retrieval-only search is not configured on this server.")

        started = time.perf_counter()
        with get_tracer().trace(
            "search",
            input={"question": request.question, "top_k": request.top_k},
            tags=["api", "search", f"mode:{mode}"],
            metadata={"request_id": get_request_id(), "mode": mode},
        ), record_stages() as stages:
            result = handle.search(SearchQuery(query=request.question, top_k=request.top_k))

        return SearchResponse(
            question=request.question,
            mode=mode,
            results=result.retrieved_chunks,
            latency_ms=(time.perf_counter() - started) * 1000,
            stages_ms=_sum_stages(stages),
        )
