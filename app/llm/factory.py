from __future__ import annotations

from app.config.settings import Settings
from app.llm.base import BaseLLM
from app.llm.exceptions import LLMConfigurationError


def create_llm(config: Settings) -> BaseLLM:
    """
    Build the LLM selected by `config.llm_provider`.

    Only the selected provider's SDK is imported and only its key is
    required, so a missing key for another provider is harmless.

    Raises
    ------
    LLMConfigurationError
        If the provider is unknown or its API key is not set.
    """
    provider = config.llm_provider

    common = {
        "model": config.llm_model,
        "temperature": config.llm_temperature,
        "max_tokens": config.llm_max_tokens,
        "timeout_seconds": config.llm_timeout_seconds,
        "max_retries": config.llm_max_retries,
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
