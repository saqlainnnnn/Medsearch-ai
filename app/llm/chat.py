from __future__ import annotations

import logging
import time
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any

from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.llm.base import BaseLLM, LLMResponse
from app.llm.exceptions import LLMError, LLMQuotaExceededError
from app.llm.rate_limit import SlidingWindowRateLimiter, estimate_tokens

logger = logging.getLogger(__name__)

# HTTP statuses worth retrying: timeout, conflict, rate limit. 5xx is
# handled separately.
RETRYABLE_STATUS_CODES = frozenset({408, 409, 429})

# A 429 asking us to wait longer than this is a quota, not a burst limit.
MAX_RETRY_AFTER_SECONDS = 120.0


@dataclass(frozen=True)
class ProviderCompletion:
    """
    What a provider call returns before it is wrapped in LLMResponse.
    """

    content: str | None
    prompt_tokens: int = 0
    completion_tokens: int = 0


class RetryingChatLLM(BaseLLM):
    """
    Base for chat-completion providers with timeout, rate limiting,
    retry and error wrapping.

    - Rate limiting: an optional client-side limiter waits before calls
      that would exceed requests/tokens per minute.
    - Retry: only transient failures (timeouts, connection errors, 408,
      409, 429, 5xx) with jittered exponential backoff, waiting at least
      as long as the provider's Retry-After. Other errors fail on the
      first attempt.
    - Quotas: a 429 whose Retry-After exceeds MAX_RETRY_AFTER_SECONDS
      (e.g. a daily cap) raises LLMQuotaExceededError right away, so
      batch jobs can stop and resume later.
    - Every failure reaches the caller as an LLMError with the SDK
      exception as `__cause__`. Prompts are never logged.
    """

    provider_name: str = "llm"

    def __init__(
        self,
        model: str,
        temperature: float,
        max_tokens: int,
        max_retries: int,
        backoff_initial_seconds: float = 1.0,
        backoff_max_seconds: float = 20.0,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._backoff_initial = backoff_initial_seconds
        self._backoff_max = backoff_max_seconds
        self._rate_limiter = rate_limiter
        self._extra_params = dict(extra_params or {})

    @property
    def model(self) -> str:
        return self._model

    @property
    def temperature(self) -> float:
        return self._temperature

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def extra_params(self) -> dict[str, Any]:
        return dict(self._extra_params)

    @abstractmethod
    def _complete(self, prompt: str) -> ProviderCompletion:
        """
        Send one chat-completion request.
        """
        raise NotImplementedError

    @abstractmethod
    def _is_transient(self, exc: BaseException) -> bool:
        """
        True if `exc` is a transient provider error worth retrying.
        """
        raise NotImplementedError

    @staticmethod
    def _status_is_transient(status_code: int | None) -> bool:
        if status_code is None:
            return False
        return status_code in RETRYABLE_STATUS_CODES or status_code >= 500

    @staticmethod
    def _retry_after(exc: BaseException) -> float | None:
        """
        Seconds from the Retry-After header of an HTTP error, if any.
        """
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if not headers:
            return None
        value = headers.get("retry-after")
        try:
            return float(value) if value is not None else None
        except (TypeError, ValueError):
            return None

    def _is_quota(self, exc: BaseException) -> bool:
        if getattr(exc, "status_code", None) != 429:
            return False
        retry_after = self._retry_after(exc)
        return retry_after is not None and retry_after > MAX_RETRY_AFTER_SECONDS

    @staticmethod
    def _is_too_large(exc: BaseException) -> bool:
        """
        A 429 for a single request that exceeds a per-minute limit on
        its own (e.g. max_tokens above an output-tokens-per-minute cap).
        Waiting can't fix it, so retrying only burns daily quota.
        """
        return (
            getattr(exc, "status_code", None) == 429
            and "request too large" in str(exc).lower()
        )

    def _should_retry(self, exc: BaseException) -> bool:
        return (
            self._is_transient(exc)
            and not self._is_quota(exc)
            and not self._is_too_large(exc)
        )

    def _wait(self, state: RetryCallState) -> float:
        backoff = wait_exponential_jitter(
            initial=self._backoff_initial,
            max=self._backoff_max,
        )(state)
        exc = state.outcome.exception() if state.outcome else None
        retry_after = self._retry_after(exc) if exc else None
        return max(backoff, retry_after or 0.0)

    def _log_retry(self, state: RetryCallState) -> None:
        exc = state.outcome.exception() if state.outcome else None
        logger.warning(
            "%s call failed (attempt %d/%d): %s%s; retrying in %.1fs",
            self.provider_name,
            state.attempt_number,
            self._max_retries + 1,
            type(exc).__name__,
            f" (status {getattr(exc, 'status_code', None)})"
            if getattr(exc, "status_code", None)
            else "",
            state.next_action.sleep if state.next_action else 0.0,
        )

    def _throttled_complete(self, prompt: str) -> ProviderCompletion:
        if self._rate_limiter is None:
            return self._complete(prompt)

        reservation = self._rate_limiter.acquire(
            estimate_tokens(prompt) + self._max_tokens,
            output_tokens=self._max_tokens,
        )
        completion = self._complete(prompt)
        used = completion.prompt_tokens + completion.completion_tokens
        if used:
            self._rate_limiter.settle(reservation, used, completion.completion_tokens)
        return completion

    def complete(
        self,
        prompt: str,
    ) -> LLMResponse:
        """
        Generate a completion.

        Raises
        ------
        LLMQuotaExceededError
            If the provider asks to wait longer than MAX_RETRY_AFTER_SECONDS.
        LLMError
            If the request fails after retries, fails with a
            non-transient error, or returns empty content.
        """
        retrying = Retrying(
            stop=stop_after_attempt(self._max_retries + 1),
            wait=self._wait,
            retry=retry_if_exception(self._should_retry),
            before_sleep=self._log_retry,
            reraise=True,
        )

        started = time.perf_counter()

        try:
            # reraise=True: when retries run out, the last SDK exception
            # surfaces here as-is, not wrapped in tenacity.RetryError.
            completion = retrying(self._throttled_complete, prompt)

        except Exception as exc:
            status = getattr(exc, "status_code", None)
            logger.error(
                "%s call failed: %s%s",
                self.provider_name,
                type(exc).__name__,
                f" (status {status})" if status else "",
            )
            if self._is_quota(exc):
                raise LLMQuotaExceededError(
                    f"{self.provider_name} quota exhausted for {self._model}; "
                    f"retry after {self._retry_after(exc):.0f}s",
                    retry_after_seconds=self._retry_after(exc),
                ) from exc
            raise LLMError(
                f"{self.provider_name} generation failed: {type(exc).__name__}"
            ) from exc

        if not completion.content:
            raise LLMError(f"{self.provider_name} returned an empty response.")

        return LLMResponse(
            text=completion.content,
            model=self._model,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            latency_ms=(time.perf_counter() - started) * 1000,
        )


class OpenAIStyleChatLLM(RetryingChatLLM):
    """
    Shared request code for providers whose SDKs follow the OpenAI
    client layout (Cerebras, Groq): `client.chat.completions.create`,
    `APIConnectionError`, `APIStatusError`.

    Subclasses set `_sdk` (the SDK module, for its exception classes)
    and build `self._client`.
    """

    _sdk: Any = None
    _client: Any

    def _complete(self, prompt: str) -> ProviderCompletion:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self._temperature,
            max_completion_tokens=self._max_tokens,
            **self._extra_params,
        )
        usage = getattr(response, "usage", None)
        return ProviderCompletion(
            content=response.choices[0].message.content,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )

    def _is_transient(self, exc: BaseException) -> bool:
        if isinstance(exc, self._sdk.APIConnectionError):  # includes timeouts
            return True
        if isinstance(exc, self._sdk.APIStatusError):
            return self._status_is_transient(exc.status_code)
        return False
