from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable

from app.schemas.document import Chunk, Document
from app.schemas.index import ChunkerConfig


@runtime_checkable
class TokenCounter(Protocol):
    """
    Measures text length in tokens.

    Chunk sizes are given in tokens of the embedding model, so the
    embedder normally provides this.
    """

    @property
    def tokenizer_name(self) -> str:
        """Identifier of the tokenizer, recorded in the index manifest."""
        ...

    def count_tokens(self, text: str) -> int:
        """Number of tokens in `text`, excluding special tokens."""
        ...


class BaseChunker(ABC):
    """
    Base interface for document chunkers.
    """

    @property
    @abstractmethod
    def config(self) -> ChunkerConfig:
        """
        Settings this chunker uses, stored in the index manifest.
        """
        raise NotImplementedError

    @abstractmethod
    def chunk(
        self,
        document: Document,
    ) -> list[Chunk]:
        """
        Split a document into searchable chunks.
        """
        raise NotImplementedError

    def chunk_with_parents(
        self,
        document: Document,
    ) -> tuple[list[Chunk], list[Chunk]]:
        """
        (chunks to index, parent passages). Chunkers that make no parents
        return an empty parent list.
        """
        return self.chunk(document), []
