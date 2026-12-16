"""
LLM decorator that records each completion as a trace "generation"
(model, prompt, output, token usage) and in Prometheus counters.

Wraps any BaseLLM, like CachedLLM does, so providers stay unaware of
observability.
"""

from __future__ import annotations

from app.llm.base import BaseLLM, LLMResponse
from app.llm.exceptions import LLMQuotaExceededError
from app.observability.metrics import Metrics
from app.observability.tracing import get_tracer


class ObservedLLM(BaseLLM):
    def __init__(
        self,
        inner: BaseLLM,
        *,
        metrics: Metrics | None = None,
        name: str = "llm.completion",
    ) -> None:
        self._inner = inner
        self._metrics = metrics
        self._name = name

    @property
    def model(self) -> str:
        return self._inner.model

    def complete(self, prompt: str) -> LLMResponse:
        with get_tracer().span(self._name, kind="generation", input=prompt) as span:
            try:
                response = self._inner.complete(prompt)
            except LLMQuotaExceededError:
                self._count("quota")
                raise
            except Exception:
                self._count("error")
                raise

            span.update(
                output=response.text,
                model=response.model,
                usage={
                    "input": response.prompt_tokens,
                    "output": response.completion_tokens,
                },
                metadata={"cached": response.cached, "provider_latency_ms": round(response.latency_ms, 1)},
            )
            if self._metrics is not None:
                self._metrics.observe_llm(
                    response.model,
                    "ok",
                    cached=response.cached,
                    prompt_tokens=response.prompt_tokens,
                    completion_tokens=response.completion_tokens,
                )
            return response

    def _count(self, outcome: str) -> None:
        if self._metrics is not None:
            self._metrics.observe_llm(self.model, outcome)
