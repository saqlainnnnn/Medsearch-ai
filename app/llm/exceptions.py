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
