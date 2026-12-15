from pathlib import Path
from unittest.mock import Mock

import pytest

from app.indexing.exceptions import IndexMismatchError, IndexNotFoundError
from app.schemas.document import (
    Chunk,
    Document,
    DocumentMetadata,
    EmbeddedChunk,
    IngestedDocument,
)
from app.schemas.index import ChunkerConfig
from app.services.indexing import IndexingError, IndexingService

CHUNKER = ChunkerConfig(name="RecursiveChunker", chunk_size=256, chunk_overlap=32)


def ingested(name: str, n_chunks: int) -> IngestedDocument:
    document = Document(
        metadata=DocumentMetadata(title=name, source=f"{name}.pdf"),
        content="text",
    )
    return IngestedDocument(
        document=document,
        sha256="b" * 64,
        page_count=1,
        embedded_chunks=[
            EmbeddedChunk(
                chunk=Chunk(document_id=document.document_id, chunk_index=i, content=f"{name} {i}"),
                embedding=[0.1, 0.2],
            )
            for i in range(n_chunks)
        ],
    )


def make_service(store: Mock, ingestion: Mock | None = None, pipeline: Mock | None = None):
    ingestion = ingestion or Mock()
    pipeline = pipeline or Mock()
    service = IndexingService(
        ingestion=ingestion,
        pipeline=pipeline,
        store=store,
        embedding_model="model-a",
        chunker_config=CHUNKER,
    )
    return service, ingestion, pipeline


@pytest.fixture
def pdf_dir(tmp_path) -> Path:
    (tmp_path / "b.pdf").write_bytes(b"%PDF")
    (tmp_path / "a.pdf").write_bytes(b"%PDF")
    (tmp_path / "notes.txt").write_text("ignored")
    return tmp_path


def test_loads_existing_index_without_ingesting(pdf_dir) -> None:
    store = Mock()
    store.load.return_value = "manifest"
    service, ingestion, _ = make_service(store)

    manifest, built = service.load_or_build(pdf_dir)

    assert (manifest, built) == ("manifest", False)
    store.load.assert_called_once()
    assert store.load.call_args.kwargs["embedding_model"] == "model-a"
    ingestion.ingest.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [IndexNotFoundError("none"), IndexMismatchError("other model")],
)
def test_builds_when_index_missing_or_incompatible(pdf_dir, error) -> None:
    store = Mock()
    store.load.side_effect = error
    service, ingestion, pipeline = make_service(store)
    ingestion.ingest.side_effect = [ingested("a", 2), ingested("b", 3)]
    ingestion.build_manifest.return_value = "new-manifest"

    manifest, built = service.load_or_build(pdf_dir)

    assert (manifest, built) == ("new-manifest", True)
    assert len(pipeline.build.call_args.args[0]) == 5
    store.save.assert_called_once()
    assert len(store.save.call_args.args[1]) == 5


def test_rebuild_skips_loading(pdf_dir) -> None:
    store = Mock()
    service, ingestion, _ = make_service(store)
    ingestion.ingest.return_value = ingested("a", 1)

    _, built = service.load_or_build(pdf_dir, rebuild=True)

    assert built is True
    store.load.assert_not_called()


def test_only_pdfs_are_ingested_in_sorted_order(pdf_dir) -> None:
    store = Mock()
    service, ingestion, _ = make_service(store)
    ingestion.ingest.return_value = ingested("x", 1)

    service.build(pdf_dir)

    assert [c.args[0].name for c in ingestion.ingest.call_args_list] == ["a.pdf", "b.pdf"]


def test_empty_directory_raises(tmp_path) -> None:
    service, _, _ = make_service(Mock())

    with pytest.raises(IndexingError, match="No PDF files"):
        service.build(tmp_path)


def test_no_extractable_text_raises(pdf_dir) -> None:
    service, ingestion, _ = make_service(Mock())
    ingestion.ingest.return_value = ingested("empty", 0)

    with pytest.raises(IndexingError, match="No text"):
        service.build(pdf_dir)
