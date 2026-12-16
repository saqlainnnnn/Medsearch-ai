from __future__ import annotations

import cerebras.cloud.sdk as cerebras_sdk
from cerebras.cloud.sdk import Cerebras

from app.llm.chat import RetryingChatLLM
from app.llm.exceptions import LLMError


class CerebrasLLM(RetryingChatLLM):
    """
    Cerebras Cloud language model client.
    """

    provider_name = "cerebras"

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
    ) -> None:
        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=max_retries,
        )

        try:
            self._client = Cerebras(
                api_key=api_key,
                timeout=timeout_seconds,
                # tenacity owns retries; SDK retries would multiply them.
                max_retries=0,
            )
        except Exception as exc:
            raise LLMError(
                "Failed to initialize Cerebras client."
            ) from exc

    def _complete(self, prompt: str) -> str | None:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self._temperature,
            max_completion_tokens=self._max_tokens,
        )
        return response.choices[0].message.content

    def _is_transient(self, exc: BaseException) -> bool:
        if isinstance(exc, cerebras_sdk.APIConnectionError):  # includes timeouts
            return True
        if isinstance(exc, cerebras_sdk.APIStatusError):
            return self._status_is_transient(exc.status_code)
        return False
