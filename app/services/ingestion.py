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
from app.schemas.document import IngestedDocument
from app.schemas.index import IndexedDocument, IndexManifest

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

    Coordinates loading, cleaning, parsing,
    chunking, and embedding.
    """

    def __init__(
        self,
        loader: BaseDocumentLoader,
        cleaner: BaseTextCleaner,
        parser: BaseDocumentParser,
        chunker: BaseChunker,
        embedder: BaseEmbedder,
    ) -> None:
        self._loader = loader
        self._cleaner = cleaner
        self._parser = parser
        self._chunker = chunker
        self._embedder = embedder

    def ingest(
        self,
        document_path: str | Path,
    ) -> IngestedDocument:
        """
        Execute the complete ingestion pipeline for one file.
        """

        document_path = Path(document_path)

        pages = self._loader.load(document_path)

        cleaned_pages = self._cleaner.clean(pages)

        document = self._parser.parse(
            cleaned_pages,
            document_path,
        )

        chunks = self._chunker.chunk(document)

        embedded_chunks = self._embedder.embed(chunks)

        logger.info(
            "Ingested %s: %d pages, %d chunks",
            document_path.name,
            len(pages),
            len(embedded_chunks),
        )

        return IngestedDocument(
            document=document,
            sha256=sha256_file(document_path),
            page_count=len(pages),
            embedded_chunks=embedded_chunks,
        )

    def build_manifest(
        self,
        ingested: Sequence[IngestedDocument],
    ) -> IndexManifest:
        """
        Describe an index built from `ingested` with this service's
        chunker and embedder.
        """
        return IndexManifest(
            embedding_model=self._embedder.model_name,
            embedding_dimension=self._embedder.dimension,
            chunker=self._chunker.config,
            documents=[
                IndexedDocument(
                    source=item.document.metadata.source,
                    title=item.document.metadata.title,
                    sha256=item.sha256,
                    page_count=item.page_count,
                    chunk_count=len(item.embedded_chunks),
                )
                for item in ingested
            ],
            chunk_count=sum(len(item.embedded_chunks) for item in ingested),
        )
