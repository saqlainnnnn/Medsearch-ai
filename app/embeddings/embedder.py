from __future__ import annotations

from collections.abc import Sequence

from sentence_transformers import SentenceTransformer

from app.config.settings import settings
from app.embeddings.base import BaseEmbedder
from app.embeddings.exceptions import EmbeddingError
from app.schemas.document import Chunk, EmbeddedChunk

# BGE v1.5 models are trained with this instruction on queries (not on passages).
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class SentenceTransformerEmbedder(BaseEmbedder):
    """
    Generates dense embeddings using a SentenceTransformer model.
    """

    def __init__(
        self,
        model_name: str | None = None,
        query_instruction: str = BGE_QUERY_INSTRUCTION,
    ) -> None:
        """
        Initialize the embedding model.

        Parameters
        ----------
        model_name : str | None
            Optional HuggingFace model override.
        query_instruction : str
            Prefix added to queries (not passages) before encoding.
        """
        self._model_name = model_name or settings.embedding_model
        self._query_instruction = query_instruction

        try:
            self._model = SentenceTransformer(self._model_name)
        except Exception as exc:
            raise EmbeddingError(
                "Failed to load embedding model."
            ) from exc

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def count_tokens(
        self,
        text: str,
    ) -> int:
        """
        Number of model tokens in `text`, excluding special tokens.

        verbose=False silences the tokenizer's "sequence longer than max
        length" warning, which fires harmlessly while the splitter
        measures whole pages.
        """
        try:
            return len(
                self._model.tokenizer.encode(
                    text,
                    add_special_tokens=False,
                    verbose=False,
                )
            )
        except Exception as exc:
            raise EmbeddingError("Failed to count tokens.") from exc

    def embed(
        self,
        chunks: Sequence[Chunk],
        batch_size: int = 64,
    ) -> list[EmbeddedChunk]:
        """
        Generate embeddings for document chunks.

        Parameters
        ----------
        chunks : Sequence[Chunk]
            Chunks to embed.

        Returns
        -------
        list[EmbeddedChunk]
            Embedded chunks.

        Raises
        ------
        EmbeddingError
            If embedding generation fails.
        """
        try:
            # index_text = context header + content (just content when the
            # chunker adds no header).
            texts = [
                chunk.index_text
                for chunk in chunks
            ]

            embeddings = self._model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            return [
                EmbeddedChunk(
                    chunk=chunk,
                    embedding=embedding.tolist(),
                )
                for chunk, embedding in zip(
                    chunks,
                    embeddings,
                    strict=True,
                )
            ]

        except Exception as exc:
            raise EmbeddingError(
                "Failed to generate embeddings."
            ) from exc

    def embed_query(
        self,
        query: str,
    ) -> list[float]:
        """
        Generate an embedding for a search query.

        Parameters
        ----------
        query : str
            User search query.

        Returns
        -------
        list[float]
            Query embedding.

        Raises
        ------
        EmbeddingError
            If embedding generation fails.
        """
        try:
            embedding = self._model.encode(
                f"{self._query_instruction}{query}",
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            return embedding.tolist()

        except Exception as exc:
            raise EmbeddingError(
                "Failed to generate query embedding."
            ) from exc
