from __future__ import annotations

from typing import Any

from app.config.settings import Settings
from app.llm.base import BaseLLM
from app.llm.exceptions import LLMConfigurationError
from app.llm.rate_limit import SlidingWindowRateLimiter


def create_llm(
    config: Settings,
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    extra_params: dict[str, Any] | None = None,
    rate_limiter: SlidingWindowRateLimiter | None = None,
) -> BaseLLM:
    """
    Build the LLM selected by `config.llm_provider`.

    Keyword overrides let callers that need a different role (e.g. an
    eval judge at temperature 0) reuse the provider wiring. Only the
    selected provider's SDK is imported and only its key is required.

    Raises
    ------
    LLMConfigurationError
        If the provider is unknown or its API key is not set.
    """
    provider = config.llm_provider

    common: dict[str, Any] = {
        "model": model or config.llm_model,
        "temperature": config.llm_temperature if temperature is None else temperature,
        "max_tokens": max_tokens or config.llm_max_tokens,
        "timeout_seconds": config.llm_timeout_seconds,
        "max_retries": config.llm_max_retries,
        "rate_limiter": rate_limiter,
        "extra_params": extra_params,
    }

    if provider == "cerebras":
        if config.cerebras_api_key is None:
            raise LLMConfigurationError(
                "LLM_PROVIDER=cerebras but CEREBRAS_API_KEY is not set."
            )
        from app.llm.cerebras import CerebrasLLM

        return CerebrasLLM(
            api_key=config.cerebras_api_key.get_secret_value(),
            **common,
        )

    if provider == "groq":
        if config.groq_api_key is None:
            raise LLMConfigurationError(
                "LLM_PROVIDER=groq but GROQ_API_KEY is not set."
            )
        from app.llm.groq import GroqLLM

        return GroqLLM(
            api_key=config.groq_api_key.get_secret_value(),
            **common,
        )

    raise LLMConfigurationError(f"Unknown LLM provider: {provider!r}")
