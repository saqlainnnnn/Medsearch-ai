"""
Test doubles for the evaluation package.
"""

from __future__ import annotations

from collections.abc import Callable

from app.llm.base import BaseLLM, LLMResponse


class ScriptedLLM(BaseLLM):
    """
    Returns responses from a function of the prompt and records prompts.
    """

    def __init__(self, respond: Callable[[str], str], model: str = "fake-model") -> None:
        self._respond = respond
        self._model = model
        self.prompts: list[str] = []

    @property
    def model(self) -> str:
        return self._model

    def complete(self, prompt: str) -> LLMResponse:
        self.prompts.append(prompt)
        return LLMResponse(
            text=self._respond(prompt),
            model=self._model,
            prompt_tokens=len(prompt) // 4,
            completion_tokens=10,
            latency_ms=5.0,
        )
