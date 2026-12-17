"""
Per-stage latency instrumentation.

Code marks stages with ``with timed("bm25"):``. One marker feeds three
consumers:

- the eval recorder: durations are collected inside an active
  ``record_stages()`` block, which the eval runner opens around each
  query. The recorder lives in a ContextVar, so concurrent requests
  (threads or asyncio tasks) never mix their timings;
- stage listeners (``add_stage_listener``), e.g. the Prometheus stage
  histogram the API registers at startup;
- the active tracer, which records the stage as a span when a trace is
  open (a no-op otherwise).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from app.observability.tracing import get_tracer

logger = logging.getLogger(__name__)

StageListener = Callable[[str, float], None]

_recorder: ContextVar[dict[str, list[float]] | None] = ContextVar(
    "stage_recorder", default=None
)
_listeners: list[StageListener] = []


def add_stage_listener(listener: StageListener) -> None:
    """Call `listener(stage, milliseconds)` after every timed stage."""
    if listener not in _listeners:
        _listeners.append(listener)


def remove_stage_listener(listener: StageListener) -> None:
    if listener in _listeners:
        _listeners.remove(listener)


@contextmanager
def timed(stage: str) -> Iterator[None]:
    """
    Record the wall-clock duration of the block under `stage`, in ms.
    """
    recorder = _recorder.get()

    with get_tracer().span(stage):
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - started) * 1000
            if recorder is not None:
                recorder.setdefault(stage, []).append(elapsed)
            for listener in tuple(_listeners):
                try:
                    listener(stage, elapsed)
                except Exception:  # instrumentation must not break the request
                    logger.warning("Stage listener failed for %s", stage, exc_info=True)


@contextmanager
def record_stages() -> Iterator[dict[str, list[float]]]:
    """
    Collect stage timings for the duration of the block.

    Yields a dict mapping stage name to the list of durations (ms); a
    stage that runs twice in one block appears twice.
    """
    recorder: dict[str, list[float]] = {}
    token = _recorder.set(recorder)
    try:
        yield recorder
    finally:
        _recorder.reset(token)
