from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

from app.schemas.document import Chunk, EmbeddedChunk
from app.schemas.retrieval import RetrievedChunk


class BaseDenseRetriever(ABC):
    """
    Base interface for dense retrieval systems.
    """

    @abstractmethod
    def build(
        self,
        embedded_chunks: Sequence[EmbeddedChunk],
    ) -> None:
        """
        Build the dense retrieval index.
        """
        raise NotImplementedError

    @abstractmethod
    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """
        Retrieve the most relevant chunks.
        """
        raise NotImplementedError

    @abstractmethod
    def save(
        self,
        directory: Path,
    ) -> None:
        """
        Write the vector index to `directory`. Chunk metadata is saved
        once by the index store, not by each retriever.
        """
        raise NotImplementedError

    @abstractmethod
    def load(
        self,
        directory: Path,
        chunks: Sequence[Chunk],
    ) -> None:
        """
        Restore the index from `directory`. `chunks` must be in the
        order used at build time: vector i belongs to chunks[i].
        """
        raise NotImplementedError
