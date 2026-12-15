from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

from app.schemas.document import Chunk
from app.schemas.retrieval import RetrievedChunk


class BaseSparseRetriever(ABC):
    """
    Base interface for sparse retrieval systems.
    """

    @abstractmethod
    def build(
        self,
        chunks: Sequence[Chunk],
    ) -> None:
        """
        Build the sparse retrieval index.
        """
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """
        Retrieve relevant chunks.
        """
        raise NotImplementedError

    @abstractmethod
    def save(
        self,
        directory: Path,
    ) -> None:
        """
        Write the index to `directory`. Chunk metadata is saved once by
        the index store, not by each retriever.
        """
        raise NotImplementedError

    @abstractmethod
    def load(
        self,
        directory: Path,
        chunks: Sequence[Chunk],
    ) -> None:
        """
        Restore the index from `directory` and the build-time `chunks`.
        """
        raise NotImplementedError
