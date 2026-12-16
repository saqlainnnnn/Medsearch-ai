"""
Custom exceptions for index persistence.
"""


class IndexStoreError(Exception):
    """
    Base exception for index persistence errors.
    """


class IndexNotFoundError(IndexStoreError):
    """
    Raised when no persisted index exists at the expected location.
    """


class IndexMismatchError(IndexStoreError):
    """
    Raised when a persisted index is incompatible with the running
    configuration (e.g. built with a different embedding model).
    """
