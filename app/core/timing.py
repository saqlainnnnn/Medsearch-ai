"""
Per-stage latency recording.

Code marks stages with ``with timed("bm25"):``. Durations are collected
only inside an active ``record_stages()`` block, which the eval runner
opens around each query, so production code pays almost nothing for the
instrumentation. The recorder lives in a ContextVar, so concurrent
requests (threads or asyncio tasks) never mix their timings.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_recorder: ContextVar[dict[str, list[float]] | None] = ContextVar(
    "stage_recorder", default=None
)


@contextmanager
def timed(stage: str) -> Iterator[None]:
    """
    Record the wall-clock duration of the block under `stage`, in ms.
    """
    recorder = _recorder.get()

    if recorder is None:
        yield
        return

    started = time.perf_counter()
    try:
        yield
    finally:
        recorder.setdefault(stage, []).append(
            (time.perf_counter() - started) * 1000
        )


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
