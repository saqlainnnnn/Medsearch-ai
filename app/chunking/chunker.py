from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.chunking.base import BaseChunker, TokenCounter
from app.chunking.exceptions import ChunkingError
from app.schemas.document import Chunk, Document
from app.schemas.index import ChunkerConfig


class RecursiveChunker(BaseChunker):
    """
    Splits a Document into overlapping chunks, measured in tokens.

    Uses LangChain's RecursiveCharacterTextSplitter to choose split points
    (paragraph, then line, then sentence, then word), with the embedding
    model's tokenizer as the length function. Each chunk gets the page
    range it covers, using the page spans on the Document.
    """

    def __init__(
        self,
        token_counter: TokenCounter,
        chunk_size: int = 256,
        chunk_overlap: int = 32,
    ) -> None:
        """
        Parameters
        ----------
        token_counter : TokenCounter
            Measures length in tokens. Normally the embedder, so chunk
            size matches the tokens the embedding model actually sees.
        chunk_size : int
            Maximum chunk length in tokens.
        chunk_overlap : int
            Tokens shared by consecutive chunks.
        """
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")

        self._token_counter = token_counter
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=token_counter.count_tokens,
            separators=[
                "\n\n",
                "\n",
                ". ",
                " ",
                "",
            ],
        )

    @property
    def config(self) -> ChunkerConfig:
        return ChunkerConfig(
            name=type(self).__name__,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            unit="tokens",
            tokenizer=self._token_counter.tokenizer_name,
        )

    def chunk(
        self,
        document: Document,
    ) -> list[Chunk]:
        """
        Split a document into searchable chunks.

        Parameters
        ----------
        document : Document
            Parsed document.

        Returns
        -------
        list[Chunk]
            Chunks with page range and source title.

        Raises
        ------
        ChunkingError
            If chunk creation fails.
        """

        try:
            texts = self._splitter.split_text(document.content)

            chunks: list[Chunk] = []
            search_from = 0

            for index, text in enumerate(texts):
                start = document.content.find(text, search_from)

                if start == -1:
                    # The splitter strips whitespace but never rewrites
                    # text, so a chunk is always a substring of the
                    # content. Fail loudly if that ever stops being true.
                    raise ChunkingError(
                        f"Chunk {index} not found in document content."
                    )

                end = start + len(text)

                # Chunk starts only move forward. Searching from just after
                # the previous start lets overlapping chunks match.
                search_from = start + 1

                page_start, page_end = document.pages_for_range(start, end)

                chunks.append(
                    Chunk(
                        document_id=document.document_id,
                        chunk_index=index,
                        content=text,
                        source_title=document.metadata.title,
                        page_number=page_start,
                        page_end=page_end,
                        section=None,
                        token_count=self._token_counter.count_tokens(text),
                    )
                )

            return chunks

        except ChunkingError:
            raise

        except Exception as exc:
            raise ChunkingError(
                "Failed to chunk document."
            ) from exc
