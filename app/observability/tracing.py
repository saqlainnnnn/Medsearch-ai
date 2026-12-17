"""
Request tracing.

A trace is one unit of work (an API query, one eval example); spans are
its steps (search, rerank, llm, ...). Code depends on the `Tracer`
interface only:

    with tracer.trace("query", input={...}, tags=["api"]) as root:
        with tracer.span("search", kind="retriever"):
            ...
        root.update(output={...})
        root.score("faithfulness", 1.0)

There is one tracer per process (`get_tracer` / `set_tracer`), like
OpenTelemetry's global provider: the API installs it at startup, the
eval runner at the start of a run, and services look it up when they
open a span. Stage timers deep in retrieval code use it too, which is
why it is not injected per service.

`NoopTracer` is the default and costs a context manager per span.
`LangfuseTracer` is used when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY
are set; the SDK is imported only then.

Spans are only recorded inside a trace: stage timers also run during
ingestion and the CLI, and those must not appear as stray one-span
traces.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Literal

from app.observability.redaction import redact_data

if TYPE_CHECKING:
    from app.config.settings import Settings

logger = logging.getLogger(__name__)

SpanKind = Literal["span", "chain", "retriever", "generation", "evaluator"]


class SpanHandle(ABC):
    """What a trace or span block yields, to attach results."""

    @property
    def trace_id(self) -> str | None:
        return None

    @abstractmethod
    def update(
        self,
        *,
        output: Any = None,
        metadata: Mapping[str, Any] | None = None,
        model: str | None = None,
        usage: Mapping[str, int] | None = None,
        error: str | None = None,
    ) -> None:
        """Attach output, metadata, model usage, or mark as failed."""

    @abstractmethod
    def score(self, name: str, value: float, comment: str | None = None) -> None:
        """Attach a numeric score to the trace (e.g. an eval metric)."""


class Tracer(ABC):
    enabled: bool = False

    @abstractmethod
    def trace(
        self,
        name: str,
        *,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
        tags: Sequence[str] = (),
    ):
        """Context manager opening a trace; yields a SpanHandle."""

    @abstractmethod
    def span(
        self,
        name: str,
        *,
        kind: SpanKind = "span",
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ):
        """
        Context manager for a step of the current trace; yields a
        SpanHandle. Outside a trace it records nothing.
        """

    def flush(self) -> None:
        """Send buffered data (call at shutdown and after batch jobs)."""


class NoopSpan(SpanHandle):
    def update(self, **_: Any) -> None:
        pass

    def score(self, name: str, value: float, comment: str | None = None) -> None:
        pass


_NOOP_SPAN = NoopSpan()


class NoopTracer(Tracer):
    enabled = False

    @contextmanager
    def trace(self, name: str, **_: Any) -> Iterator[SpanHandle]:
        yield _NOOP_SPAN

    @contextmanager
    def span(self, name: str, **_: Any) -> Iterator[SpanHandle]:
        yield _NOOP_SPAN


# True while a trace is open in this context (thread / task).
_in_trace: ContextVar[bool] = ContextVar("in_trace", default=False)


class _LangfuseSpan(SpanHandle):
    def __init__(self, observation: Any) -> None:
        self._obs = observation

    @property
    def trace_id(self) -> str | None:
        return getattr(self._obs, "trace_id", None)

    def update(
        self,
        *,
        output: Any = None,
        metadata: Mapping[str, Any] | None = None,
        model: str | None = None,
        usage: Mapping[str, int] | None = None,
        error: str | None = None,
    ) -> None:
        fields: dict[str, Any] = {}
        if output is not None:
            fields["output"] = output
        if metadata:
            fields["metadata"] = dict(metadata)
        if model:
            fields["model"] = model
        if usage:
            fields["usage_details"] = dict(usage)
        if error:
            fields["level"] = "ERROR"
            fields["status_message"] = error[:500]
        if fields:
            self._obs.update(**fields)

    def score(self, name: str, value: float, comment: str | None = None) -> None:
        self._obs.score_trace(name=name, value=float(value), comment=comment)


def _trace_metadata(metadata: Mapping[str, Any] | None) -> dict[str, str]:
    # Trace-level (propagated) metadata must be short strings.
    return {str(k): str(v)[:200] for k, v in (metadata or {}).items() if v is not None}


def _mask(*, data: Any, **_: Any) -> Any:
    return redact_data(data)


class LangfuseTracer(Tracer):
    """
    Adapter over the Langfuse SDK (v5, OpenTelemetry based). Inputs and
    outputs pass through the PII redactor before export. With
    `capture_content=False` only names, timings, usage and metadata are
    sent, never question or answer text.

    `client` is injectable for tests; otherwise one is built from keys.
    """

    enabled = True

    def __init__(
        self,
        *,
        public_key: str | None = None,
        secret_key: str | None = None,
        host: str | None = None,
        environment: str | None = None,
        release: str | None = None,
        capture_content: bool = True,
        client: Any = None,
        **client_kwargs: Any,
    ) -> None:
        if client is None:
            from langfuse import Langfuse

            client = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                base_url=host,
                environment=environment,
                release=release,
                mask=_mask,
                **client_kwargs,
            )
        self._client = client
        self._capture = capture_content

    def _content(self, value: Any) -> Any:
        return value if self._capture else None

    @contextmanager
    def trace(
        self,
        name: str,
        *,
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
        tags: Sequence[str] = (),
    ) -> Iterator[SpanHandle]:
        from langfuse import propagate_attributes

        with propagate_attributes(
            trace_name=name,
            tags=list(tags) or None,
            metadata=_trace_metadata(metadata) or None,
        ):
            with self._client.start_as_current_observation(
                name=name, as_type="chain", input=self._content(input)
            ) as observation:
                token = _in_trace.set(True)
                handle = _LangfuseSpan(observation)
                try:
                    yield _ContentFilteringSpan(handle, self._capture)
                except BaseException as exc:
                    handle.update(error=f"{type(exc).__name__}: {exc}")
                    raise
                finally:
                    _in_trace.reset(token)

    @contextmanager
    def span(
        self,
        name: str,
        *,
        kind: SpanKind = "span",
        input: Any = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        if not _in_trace.get():
            yield _NOOP_SPAN
            return
        with self._client.start_as_current_observation(
            name=name,
            as_type=kind,
            input=self._content(input),
            metadata=dict(metadata) if metadata else None,
        ) as observation:
            handle = _LangfuseSpan(observation)
            try:
                yield _ContentFilteringSpan(handle, self._capture)
            except BaseException as exc:
                handle.update(error=f"{type(exc).__name__}: {exc}")
                raise

    def flush(self) -> None:
        try:
            self._client.flush()
        except Exception:  # tracing must never break the caller
            logger.warning("Langfuse flush failed", exc_info=True)


class _ContentFilteringSpan(SpanHandle):
    """Drops `output` when content capture is off."""

    def __init__(self, inner: SpanHandle, capture: bool) -> None:
        self._inner = inner
        self._capture = capture

    @property
    def trace_id(self) -> str | None:
        return self._inner.trace_id

    def update(self, *, output: Any = None, **kwargs: Any) -> None:
        self._inner.update(output=output if self._capture else None, **kwargs)

    def score(self, name: str, value: float, comment: str | None = None) -> None:
        try:
            self._inner.score(name, value, comment)
        except Exception:
            logger.warning("Could not record score %s", name, exc_info=True)


# ---------------------------------------------------------------------
# Process-wide tracer
# ---------------------------------------------------------------------

_tracer: Tracer = NoopTracer()


def get_tracer() -> Tracer:
    return _tracer


def set_tracer(tracer: Tracer) -> Tracer:
    """Install `tracer`; returns the previous one (for tests)."""
    global _tracer
    previous, _tracer = _tracer, tracer
    return previous


def build_tracer(config: Settings) -> Tracer:
    """
    LangfuseTracer when both keys are set, else NoopTracer. A missing or
    broken SDK degrades to NoopTracer with a warning: tracing is never a
    reason for the app not to start.
    """
    if config.langfuse_public_key is None or config.langfuse_secret_key is None:
        return NoopTracer()
    try:
        tracer = LangfuseTracer(
            public_key=config.langfuse_public_key.get_secret_value(),
            secret_key=config.langfuse_secret_key.get_secret_value(),
            host=config.langfuse_host,
            environment=config.langfuse_environment,
            capture_content=config.trace_content,
        )
    except Exception:
        logger.warning("Langfuse tracing disabled: client setup failed", exc_info=True)
        return NoopTracer()
    logger.info("Langfuse tracing enabled (host=%s)", config.langfuse_host)
    return tracer
