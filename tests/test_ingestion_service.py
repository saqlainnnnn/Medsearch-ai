import hashlib
from pathlib import Path
from unittest.mock import Mock

from app.schemas.document import (
    Chunk,
    Document,
    DocumentMetadata,
    EmbeddedChunk,
    IngestedDocument,
)
from app.schemas.index import ChunkerConfig
from app.services.ingestion import IngestionService, sha256_file


def make_document() -> Document:
    return Document(
        metadata=DocumentMetadata(title="Guide", source="guide.pdf"),
        content="Some text.",
    )


def make_service(document: Document, n_chunks: int = 1):
    loader, cleaner, parser, chunker, embedder = Mock(), Mock(), Mock(), Mock(), Mock()

    loader.load.return_value = ["page1", "page2"]
    cleaner.clean.return_value = ["clean page1", "clean page2"]
    parser.parse.return_value = document
    chunks = [
        Chunk(document_id=document.document_id, chunk_index=i, content=f"c{i}")
        for i in range(n_chunks)
    ]
    chunker.chunk.return_value = chunks
    chunker.config = ChunkerConfig(name="RecursiveChunker", chunk_size=256, chunk_overlap=32)
    embedder.embed.return_value = [EmbeddedChunk(chunk=c, embedding=[0.1]) for c in chunks]
    embedder.model_name = "model-a"
    embedder.dimension = 384

    service = IngestionService(
        loader=loader,
        cleaner=cleaner,
        parser=parser,
        chunker=chunker,
        embedder=embedder,
    )
    return service, (loader, cleaner, parser, chunker, embedder)


def test_ingestion_pipeline(tmp_path) -> None:
    pdf = tmp_path / "document.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    document = make_document()
    service, (loader, cleaner, parser, chunker, embedder) = make_service(document)

    result = service.ingest(pdf)

    assert isinstance(result, IngestedDocument)
    assert result.document is document or result.document == document
    assert len(result.embedded_chunks) == 1
    assert result.page_count == 2

    loader.load.assert_called_once_with(pdf)
    cleaner.clean.assert_called_once_with(["page1", "page2"])
    parser.parse.assert_called_once_with(["clean page1", "clean page2"], pdf)
    chunker.chunk.assert_called_once_with(document)
    embedder.embed.assert_called_once()


def test_ingest_hashes_file_bytes(tmp_path) -> None:
    pdf = tmp_path / "document.pdf"
    pdf.write_bytes(b"%PDF-1.4 content")
    service, _ = make_service(make_document())

    result = service.ingest(pdf)

    assert result.sha256 == hashlib.sha256(b"%PDF-1.4 content").hexdigest()


def test_sha256_file_reads_in_blocks(tmp_path) -> None:
    path = tmp_path / "big.bin"
    data = b"x" * 10_000
    path.write_bytes(data)

    assert sha256_file(path, block_size=1024) == hashlib.sha256(data).hexdigest()


def test_build_manifest(tmp_path) -> None:
    pdf = tmp_path / "guide.pdf"
    pdf.write_bytes(b"%PDF")
    service, _ = make_service(make_document(), n_chunks=3)

    manifest = service.build_manifest([service.ingest(pdf)])

    assert manifest.embedding_model == "model-a"
    assert manifest.embedding_dimension == 384
    assert manifest.chunker.unit == "tokens"
    assert manifest.chunk_count == 3
    assert manifest.documents[0].title == "Guide"
    assert manifest.documents[0].chunk_count == 3
    assert manifest.documents[0].page_count == 2
    assert len(manifest.documents[0].sha256) == 64
