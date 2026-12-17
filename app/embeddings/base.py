from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from app.schemas.document import Chunk, EmbeddedChunk


class BaseEmbedder(ABC):
    """
    Base interface for embedding generators.

    An embedder is also a TokenCounter (see app.chunking.base), so
    chunk sizes can be measured in the model's own tokens.
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """
        Identifier of the embedding model, recorded in index manifests.
        """
        raise NotImplementedError

    @property
    @abstractmethod
    def dimension(self) -> int:
        """
        Length of the embedding vectors.
        """
        raise NotImplementedError

    @property
    def tokenizer_name(self) -> str:
        return self.model_name

    @abstractmethod
    def count_tokens(
        self,
        text: str,
    ) -> int:
        """
        Number of model tokens in `text`, excluding special tokens.
        """
        raise NotImplementedError

    @abstractmethod
    def embed(
        self,
        chunks: Sequence[Chunk],
        batch_size: int = 64,
    ) -> list[EmbeddedChunk]:
        """
        Generate embeddings for document chunks, encoding `batch_size`
        texts per forward pass. Embeds `chunk.index_text`.
        """
        raise NotImplementedError

    @abstractmethod
    def embed_query(
        self,
        query: str,
    ) -> list[float]:
        """
        Generate an embedding for a search query.
        """
        raise NotImplementedError
