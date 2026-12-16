from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable


class SlidingWindowRateLimiter:
    """
    Client-side limiter for requests and tokens per rolling minute.

    Waiting before a request is cheaper than sending it and getting a
    429: provider retry hints are coarse and a 429 still uses up a
    request against some quotas.

    Token counts are reserved before the call (prompt estimate plus the
    completion budget) and corrected to actual usage with `settle()`
    afterwards, so a generous max_tokens doesn't throttle for nothing.

    Some providers also cap output tokens per minute separately (Groq's
    free tier allows 1000/min on some models); `output_tokens_per_minute`
    tracks that budget the same way.
    """

    def __init__(
        self,
        requests_per_minute: int | None = None,
        tokens_per_minute: int | None = None,
        output_tokens_per_minute: int | None = None,
        window_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._rpm = requests_per_minute
        self._tpm = tokens_per_minute
        self._otpm = output_tokens_per_minute
        self._window = window_seconds
        self._clock = clock
        self._sleep = sleep
        self._events: deque[list[float]] = deque()  # [timestamp, tokens, output tokens]
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        while self._events and now - self._events[0][0] >= self._window:
            self._events.popleft()

    def _budget_wait(self, now: float, slot: int, budget: int | None, tokens: int) -> float:
        if budget is None:
            return 0.0
        used = sum(e[slot] for e in self._events)
        # A single request larger than the whole budget still goes
        # through once the window is empty, or it would wait forever.
        if used + tokens <= budget or not self._events:
            return 0.0
        # Wait until enough old events expire.
        excess = used + tokens - budget
        freed = 0.0
        for event in self._events:
            freed += event[slot]
            if freed >= excess:
                return event[0] + self._window - now
        return 0.0

    def _wait_time(self, now: float, tokens: int, output_tokens: int) -> float:
        self._prune(now)

        waits = [0.0]

        if self._rpm is not None and len(self._events) >= self._rpm:
            waits.append(self._events[0][0] + self._window - now)

        waits.append(self._budget_wait(now, 1, self._tpm, tokens))
        waits.append(self._budget_wait(now, 2, self._otpm, output_tokens))

        return max(waits)

    def acquire(self, tokens: int, output_tokens: int = 0) -> list[float]:
        """
        Block until a request of `tokens` total (of which up to
        `output_tokens` output) fits. Returns a reservation handle for
        `settle()`.
        """
        while True:
            with self._lock:
                now = self._clock()
                wait = self._wait_time(now, tokens, output_tokens)
                if wait <= 0:
                    event = [now, tokens, output_tokens]
                    self._events.append(event)
                    return event

            self._sleep(wait)

    def settle(
        self,
        reservation: list[float],
        actual_tokens: int,
        actual_output_tokens: int | None = None,
    ) -> None:
        """
        Replace a reservation's estimates with the tokens actually used.
        """
        with self._lock:
            reservation[1] = actual_tokens
            if actual_output_tokens is not None:
                reservation[2] = actual_output_tokens


def estimate_tokens(text: str) -> int:
    """
    Rough token estimate (about 4 characters per token for English).
    """
    return max(1, len(text) // 4)
