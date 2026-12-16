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
    chunker.chunk_with_parents.return_value = (chunks, [])
    chunker.config = ChunkerConfig(name="RecursiveChunker", chunk_size=256, chunk_overlap=32)
    embedder.embed.side_effect = lambda cs, batch_size: [EmbeddedChunk(chunk=c, embedding=[0.1]) for c in cs]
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
    chunker.chunk_with_parents.assert_called_once_with(document)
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


def test_ingest_many_embeds_all_documents_in_one_batch(tmp_path) -> None:
    pdfs = []
    for name in ("a", "b"):
        pdf = tmp_path / f"{name}.pdf"
        pdf.write_bytes(name.encode())
        pdfs.append(pdf)
    first, second = make_document(), make_document()
    service, (_, _, parser, chunker, embedder) = make_service(first)
    parser.parse.side_effect = [first, second]
    parent = Chunk(document_id=second.document_id, chunk_index=0, content="parent")
    chunker.chunk_with_parents.side_effect = [
        ([Chunk(document_id=first.document_id, chunk_index=i, content=f"a{i}") for i in range(2)], []),
        ([Chunk(document_id=second.document_id, chunk_index=0, content="b0")], [parent]),
    ]

    results = service.ingest_many(pdfs, sha256s=["1" * 64, "2" * 64])

    embedder.embed.assert_called_once()
    assert [c.content for c in embedder.embed.call_args.args[0]] == ["a0", "a1", "b0"]
    assert embedder.embed.call_args.kwargs == {"batch_size": 64}
    assert [len(r.embedded_chunks) for r in results] == [2, 1]
    assert [r.sha256 for r in results] == ["1" * 64, "2" * 64]
    assert results[1].parents == [parent]
    assert results[1].embedded_chunks[0].chunk.content == "b0"
