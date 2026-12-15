from __future__ import annotations

import logging
from abc import abstractmethod

from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from app.llm.base import BaseLLM
from app.llm.exceptions import LLMError

logger = logging.getLogger(__name__)

# HTTP statuses worth retrying: timeout, conflict, rate limit. 5xx is
# handled separately.
RETRYABLE_STATUS_CODES = frozenset({408, 409, 429})


class RetryingChatLLM(BaseLLM):
    """
    Base for chat-completion providers with timeout, retry and error
    wrapping.

    Retries only transient failures (timeouts, connection errors, 408,
    409, 429, 5xx) with jittered exponential backoff. Other errors (bad
    request, auth, unknown model) fail on the first attempt: retrying
    them only adds latency. Every failure reaches the caller as LLMError,
    with the SDK exception chained as `__cause__`.

    Subclasses build the provider client (with the SDK's own retries
    turned off, so retries don't stack) and say which SDK exceptions
    are transient.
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
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._backoff_initial = backoff_initial_seconds
        self._backoff_max = backoff_max_seconds

    @property
    def model(self) -> str:
        return self._model

    @abstractmethod
    def _complete(self, prompt: str) -> str | None:
        """
        Send one chat-completion request and return the message content.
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

    def generate(
        self,
        prompt: str,
    ) -> str:
        """
        Generate text from a prompt.

        Raises
        ------
        LLMError
            If the request fails after retries, fails with a
            non-transient error, or returns empty content.
        """
        retrying = Retrying(
            stop=stop_after_attempt(self._max_retries + 1),
            wait=wait_exponential_jitter(
                initial=self._backoff_initial,
                max=self._backoff_max,
            ),
            retry=retry_if_exception(self._is_transient),
            before_sleep=self._log_retry,
            reraise=True,
        )

        try:
            # reraise=True: when retries run out, the last SDK exception
            # surfaces here as-is, not wrapped in tenacity.RetryError.
            content = retrying(self._complete, prompt)

        except Exception as exc:
            logger.error(
                "%s call failed: %s%s",
                self.provider_name,
                type(exc).__name__,
                f" (status {getattr(exc, 'status_code', None)})"
                if getattr(exc, "status_code", None)
                else "",
            )
            raise LLMError(
                f"{self.provider_name} generation failed: {type(exc).__name__}"
            ) from exc

        if not content:
            raise LLMError(f"{self.provider_name} returned an empty response.")

        return content
