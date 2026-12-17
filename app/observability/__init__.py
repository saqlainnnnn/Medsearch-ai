"""
Observability: structured logs with request IDs and PII redaction,
Prometheus metrics, and optional Langfuse tracing.
"""

from app.observability.context import get_request_id, new_request_id, request_context
from app.observability.metrics import Metrics, default_metrics
from app.observability.redaction import redact, redact_data
from app.observability.tracing import (
    LangfuseTracer,
    NoopTracer,
    SpanHandle,
    Tracer,
    build_tracer,
    get_tracer,
    set_tracer,
)

__all__ = [
    "LangfuseTracer",
    "Metrics",
    "NoopTracer",
    "SpanHandle",
    "Tracer",
    "build_tracer",
    "default_metrics",
    "get_request_id",
    "get_tracer",
    "new_request_id",
    "redact",
    "redact_data",
    "request_context",
    "set_tracer",
]
