from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path

from app.chunking.base import BaseChunker
from app.embeddings.base import BaseEmbedder
from app.ingestion.cleaner import BaseTextCleaner
from app.ingestion.loader import BaseDocumentLoader
from app.ingestion.parser import BaseDocumentParser
from app.schemas.document import Chunk, Document, EmbeddedChunk, IngestedDocument

logger = logging.getLogger(__name__)


def sha256_file(path: Path, block_size: int = 1 << 20) -> str:
    """
    SHA-256 of a file's bytes, read in blocks.
    """
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


class IngestionService:
    """
    High-level ingestion service.

    Coordinates loading, cleaning, parsing, chunking, and embedding.
    """

    def __init__(
        self,
        loader: BaseDocumentLoader,
        cleaner: BaseTextCleaner,
        parser: BaseDocumentParser,
        chunker: BaseChunker,
        embedder: BaseEmbedder,
        embedding_batch_size: int = 64,
    ) -> None:
        self._loader = loader
        self._cleaner = cleaner
        self._parser = parser
        self._chunker = chunker
        self._embedder = embedder
        self._batch_size = embedding_batch_size

    @property
    def chunker(self) -> BaseChunker:
        return self._chunker

    @property
    def embedder(self) -> BaseEmbedder:
        return self._embedder

    def parse(self, document_path: Path) -> tuple[Document, int]:
        """
        Load, clean and parse one file. Returns (document, page count).
        """
        pages = self._loader.load(document_path)
        document = self._parser.parse(self._cleaner.clean(pages), document_path)
        return document, len(pages)

    def chunk(self, document: Document) -> tuple[list[Chunk], list[Chunk]]:
        """
        (chunks to index, parent passages). Parents are empty for
        chunkers that don't make them.
        """
        return self._chunker.chunk_with_parents(document)

    def ingest_many(
        self,
        document_paths: Sequence[str | Path],
        sha256s: Sequence[str] | None = None,
    ) -> list[IngestedDocument]:
        """
        Ingest several files, embedding all their chunks together in
        batches of `embedding_batch_size` (one model pass over the whole
        set instead of one per document).
        """
        paths = [Path(p) for p in document_paths]
        hashes = list(sha256s) if sha256s is not None else [sha256_file(p) for p in paths]

        parsed: list[tuple[Path, str, Document, int, list[Chunk], list[Chunk]]] = []
        for path, digest in zip(paths, hashes, strict=True):
            document, page_count = self.parse(path)
            chunks, parents = self.chunk(document)
            parsed.append((path, digest, document, page_count, chunks, parents))

        all_chunks = [chunk for item in parsed for chunk in item[4]]
        embedded = self._embedder.embed(all_chunks, batch_size=self._batch_size) if all_chunks else []

        results: list[IngestedDocument] = []
        cursor = 0
        for path, digest, document, page_count, chunks, parents in parsed:
            doc_embedded: list[EmbeddedChunk] = embedded[cursor : cursor + len(chunks)]
            cursor += len(chunks)
            logger.info(
                "Ingested %s: %d pages, %d chunks, %d parents",
                path.name, page_count, len(chunks), len(parents),
            )
            results.append(
                IngestedDocument(
                    document=document,
                    sha256=digest,
                    page_count=page_count,
                    embedded_chunks=doc_embedded,
                    parents=parents,
                )
            )
        return results

    def ingest(
        self,
        document_path: str | Path,
    ) -> IngestedDocument:
        """
        Execute the complete ingestion pipeline for one file.
        """
        return self.ingest_many([document_path])[0]
