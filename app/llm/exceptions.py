"""
Custom exceptions for LLM generation.
"""


class LLMError(Exception):
    """
    Raised when an LLM operation fails.
    """


class LLMConfigurationError(LLMError):
    """
    Raised when the LLM cannot be built from configuration
    (unknown provider, missing API key).
    """


class LLMQuotaExceededError(LLMError):
    """
    Raised when the provider rejects requests for longer than it is
    worth waiting (e.g. a daily request quota). Retrying in-process is
    pointless; batch jobs should stop and resume later.
    """

    def __init__(self, message: str, retry_after_seconds: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds
