"""
Prometheus metrics, exposed at GET /metrics.

All series live in one `Metrics` object with its own registry, so tests
build a fresh one and the app's default instance is the only global.

Label values are bounded: routes are the matched path template (never
the raw URL), models come from config, stages are a fixed set of names
in code. Nothing user-controlled becomes a label.

Single-process only: with several uvicorn workers each has its own
counters (see docs/observability.md).
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from app.schemas.index import IndexManifest

# Request latency is dominated by the LLM call (seconds), stages range
# from sub-millisecond (RRF) to seconds (rerank on CPU, LLM).
REQUEST_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30, 60)
STAGE_BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8, 15, 30)


class Metrics:
    content_type = CONTENT_TYPE_LATEST

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        r = self.registry

        self.http_requests = Counter(
            "medsearch_http_requests_total",
            "HTTP requests by route template, method and status code.",
            ["method", "route", "status"],
            registry=r,
        )
        self.http_latency = Histogram(
            "medsearch_http_request_duration_seconds",
            "HTTP request latency.",
            ["method", "route"],
            buckets=REQUEST_BUCKETS,
            registry=r,
        )
        self.stage_latency = Histogram(
            "medsearch_stage_duration_seconds",
            "Pipeline stage latency (embed_query, bm25, dense, rrf, rerank, llm).",
            ["stage"],
            buckets=STAGE_BUCKETS,
            registry=r,
        )
        self.llm_requests = Counter(
            "medsearch_llm_requests_total",
            "LLM completions by outcome (ok, error, quota) and whether served from cache.",
            ["model", "outcome", "cached"],
            registry=r,
        )
        self.llm_tokens = Counter(
            "medsearch_llm_tokens_total",
            "LLM tokens by kind (prompt, completion). Cached responses are not counted.",
            ["model", "kind"],
            registry=r,
        )
        self.answers = Counter(
            "medsearch_answers_total",
            "Answers by whether they cited any retrieved context.",
            ["grounded"],
            registry=r,
        )
        self.index_info = Gauge(
            "medsearch_index_info",
            "The index being served (value is always 1).",
            ["version", "embedding_model", "chunker"],
            registry=r,
        )
        self.index_chunks = Gauge(
            "medsearch_index_chunks",
            "Chunks in the index being served.",
            registry=r,
        )
        self.index_documents = Gauge(
            "medsearch_index_documents",
            "Documents in the index being served.",
            registry=r,
        )

    # -- recording helpers ------------------------------------------------

    def observe_request(self, method: str, route: str, status: int, seconds: float) -> None:
        self.http_requests.labels(method, route, str(status)).inc()
        self.http_latency.labels(method, route).observe(seconds)

    def observe_stage(self, stage: str, milliseconds: float) -> None:
        self.stage_latency.labels(stage).observe(milliseconds / 1000)

    def observe_llm(
        self,
        model: str,
        outcome: str,
        *,
        cached: bool = False,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ) -> None:
        self.llm_requests.labels(model, outcome, str(cached).lower()).inc()
        if not cached:
            if prompt_tokens:
                self.llm_tokens.labels(model, "prompt").inc(prompt_tokens)
            if completion_tokens:
                self.llm_tokens.labels(model, "completion").inc(completion_tokens)

    def observe_answer(self, grounded: bool) -> None:
        self.answers.labels(str(grounded).lower()).inc()

    def set_index(self, manifest: IndexManifest | None) -> None:
        self.index_info.clear()
        if manifest is None:
            self.index_chunks.set(0)
            self.index_documents.set(0)
            return
        self.index_info.labels(
            manifest.version or "unknown", manifest.embedding_model, manifest.chunker.name
        ).set(1)
        self.index_chunks.set(manifest.chunk_count)
        self.index_documents.set(len(manifest.documents))

    def render(self) -> bytes:
        return generate_latest(self.registry)


_default: Metrics | None = None


def default_metrics() -> Metrics:
    """The process-wide instance the app serves at /metrics."""
    global _default
    if _default is None:
        _default = Metrics()
    return _default
