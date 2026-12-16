from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, ConfigDict, Field


class LLMResponse(BaseModel):
    """
    One completion with the metadata needed for cost and latency tracking.
    """

    model_config = ConfigDict(extra="forbid")

    text: str
    model: str
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    cached: bool = Field(
        default=False,
        description="True when served from a cache instead of the provider.",
    )


class BaseLLM(ABC):
    """
    Base interface for language models.
    """

    @property
    @abstractmethod
    def model(self) -> str:
        """
        Identifier of the underlying model.
        """
        raise NotImplementedError

    @abstractmethod
    def complete(
        self,
        prompt: str,
    ) -> LLMResponse:
        """
        Generate a completion with usage metadata.
        """
        raise NotImplementedError

    def generate(
        self,
        prompt: str,
    ) -> str:
        """
        Generate text from a prompt.

        Parameters
        ----------
        prompt : str
            Prompt sent to the language model.

        Returns
        -------
        str
            Generated response.
        """
        return self.complete(prompt).text
