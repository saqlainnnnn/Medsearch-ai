"""
LLM roles used by the evaluation tooling.

Three roles, three different models, so no model grades itself:

- system under test (SUT): what the app uses (settings.llm_model).
- judge: grades answers and filters questions. Strongest model, temperature 0.
- generator: writes candidate questions. A different model family from
  both, so questions aren't phrased in the style the SUT and judge share.

Every role goes through a disk cache and a per-model rate limiter.
Defaults match Groq's free tier (8K tokens/min per model; some models
also cap output at 1K tokens/min).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.config.settings import Settings
from app.llm.cache import CachedLLM
from app.llm.factory import create_llm
from app.llm.rate_limit import SlidingWindowRateLimiter

DEFAULT_CACHE_DIR = Path("eval/.cache/llm")

JSON_MODE = {"response_format": {"type": "json_object"}}


@dataclass(frozen=True)
class LLMRole:
    name: str
    model: str
    temperature: float
    max_tokens: int
    extra_params: dict[str, Any] = field(default_factory=dict)
    tokens_per_minute: int = 7000  # headroom under an 8K TPM limit
    requests_per_minute: int = 25
    output_tokens_per_minute: int | None = None

    def describe(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "extra_params": self.extra_params,
        }


def sut_role(config: Settings) -> LLMRole:
    return LLMRole(
        name="sut",
        model=config.llm_model,
        temperature=config.llm_temperature,
        max_tokens=config.llm_max_tokens,
    )


def judge_role(model: str = "openai/gpt-oss-120b") -> LLMRole:
    return LLMRole(
        name="judge",
        model=model,
        temperature=0.0,
        max_tokens=4096,  # reasoning tokens count against this
        extra_params={**JSON_MODE, "reasoning_effort": "medium"},
    )


def generator_role(model: str = "qwen/qwen3.8-27b") -> LLMRole:
    return LLMRole(
        name="generator",
        model=model,
        temperature=0.7,  # variety across questions; the cache keeps reruns stable
        # Groq's free tier caps this model at 1000 output tokens/min and
        # rejects any request whose max_tokens alone exceeds that.
        max_tokens=900,
        extra_params={**JSON_MODE, "reasoning_effort": "none"},
        output_tokens_per_minute=950,
    )


def build_llm(
    config: Settings,
    role: LLMRole,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> CachedLLM:
    inner = create_llm(
        config,
        model=role.model,
        temperature=role.temperature,
        max_tokens=role.max_tokens,
        extra_params=role.extra_params or None,
        rate_limiter=SlidingWindowRateLimiter(
            requests_per_minute=role.requests_per_minute,
            tokens_per_minute=role.tokens_per_minute,
            output_tokens_per_minute=role.output_tokens_per_minute,
        ),
    )
    return CachedLLM(inner, cache_dir, namespace=role.name)
