from __future__ import annotations

from typing import Any

import cerebras.cloud.sdk as provider_sdk
from cerebras.cloud.sdk import Cerebras

from app.llm.chat import OpenAIStyleChatLLM
from app.llm.exceptions import LLMError
from app.llm.rate_limit import SlidingWindowRateLimiter


class CerebrasLLM(OpenAIStyleChatLLM):
    """
    Cerebras Cloud language model client.
    """

    provider_name = "cerebras"
    _sdk = provider_sdk

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        rate_limiter: SlidingWindowRateLimiter | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            max_retries=max_retries,
            rate_limiter=rate_limiter,
            extra_params=extra_params,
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
