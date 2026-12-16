"""A Tracer that records traces and spans in memory, for assertions."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from app.observability.tracing import SpanHandle, Tracer


@dataclass
class RecordedSpan(SpanHandle):
    name: str
    kind: str = "span"
    input: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)
    tags: list[str] = field(default_factory=list)
    updates: list[dict[str, Any]] = field(default_factory=list)
    scores: dict[str, float] = field(default_factory=dict)
    children: list["RecordedSpan"] = field(default_factory=list)
    error: str | None = None

    def update(self, **fields: Any) -> None:
        self.updates.append({k: v for k, v in fields.items() if v is not None})
        if fields.get("error"):
            self.error = fields["error"]

    def score(self, name: str, value: float, comment: str | None = None) -> None:
        self.scores[name] = value

    @property
    def output(self) -> Any:
        return next((u["output"] for u in reversed(self.updates) if "output" in u), None)

    def find(self, name: str) -> "RecordedSpan | None":
        for child in self.children:
            if child.name == name:
                return child
            found = child.find(name)
            if found:
                return found
        return None


class RecordingTracer(Tracer):
    enabled = True

    def __init__(self) -> None:
        self.traces: list[RecordedSpan] = []
        self._stack: list[RecordedSpan] = []
        self.flushed = 0

    @contextmanager
    def trace(self, name: str, *, input: Any = None, metadata=None, tags=()) -> Iterator[RecordedSpan]:
        root = RecordedSpan(name=name, kind="trace", input=input, metadata=dict(metadata or {}), tags=list(tags))
        self.traces.append(root)
        with self._push(root):
            yield root

    @contextmanager
    def span(self, name: str, *, kind: str = "span", input: Any = None, metadata=None) -> Iterator[RecordedSpan]:
        if not self._stack:  # same rule as LangfuseTracer: nothing outside a trace
            yield RecordedSpan(name=name)
            return
        span = RecordedSpan(name=name, kind=kind, input=input, metadata=dict(metadata or {}))
        self._stack[-1].children.append(span)
        with self._push(span):
            yield span

    @contextmanager
    def _push(self, span: RecordedSpan) -> Iterator[None]:
        self._stack.append(span)
        try:
            yield
        except BaseException as exc:
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            self._stack.pop()

    def flush(self) -> None:
        self.flushed += 1
