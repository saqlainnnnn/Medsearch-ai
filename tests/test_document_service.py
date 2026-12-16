import uuid

import fitz
import pytest

from app.schemas.index import ChunkerConfig, IndexedDocument, IndexManifest
from app.services.documents import DocumentNotFoundError, DocumentService, highlight_fragments

TEXT = "Metformin is the preferred initial pharmacologic agent for type 2 diabetes in adults."


@pytest.fixture
def setup(tmp_path):
    pdf = fitz.open()
    for i in range(2):
        page = pdf.new_page()
        page.insert_text((72, 72), f"Page {i + 1}. {TEXT if i == 1 else 'Nothing relevant here.'}", fontsize=10)
    pdf.save(tmp_path / "guide.pdf")
    doc = IndexedDocument(
        document_id=uuid.uuid4(), source="guide.pdf", title="Guide", sha256="0" * 64, page_count=2, chunk_count=1
    )
    manifest = IndexManifest(
        version="v1", embedding_model="bge", embedding_dimension=384,
        chunker=ChunkerConfig(name="X", chunk_size=256, chunk_overlap=32), chunk_count=1, documents=[doc],
    )
    return DocumentService(tmp_path, manifest), doc


def test_lists_indexed_documents(setup) -> None:
    service, doc = setup
    assert [d.title for d in service.documents()] == ["Guide"]


def test_renders_page_png_with_highlight(setup) -> None:
    service, doc = setup

    plain = service.render_page(doc.document_id, 2)
    marked = service.render_page(doc.document_id, 2, highlight=TEXT)

    assert plain.startswith(b"\x89PNG") and marked.startswith(b"\x89PNG")
    assert plain != marked  # the highlight changed the pixels
    assert service.render_page(doc.document_id, 2, highlight=TEXT) is marked  # cached


@pytest.mark.parametrize("page", [0, 3])
def test_page_out_of_range(setup, page: int) -> None:
    service, doc = setup
    with pytest.raises(DocumentNotFoundError):
        service.render_page(doc.document_id, page)


def test_unknown_document_and_missing_file(setup, tmp_path) -> None:
    service, doc = setup
    with pytest.raises(DocumentNotFoundError):
        service.render_page(uuid.uuid4(), 1)
    (tmp_path / "guide.pdf").unlink()
    with pytest.raises(DocumentNotFoundError, match="not available"):
        service.render_page(doc.document_id, 1)


def test_highlight_fragments_cover_the_text() -> None:
    fragments = highlight_fragments("one two three four five six seven eight nine ten eleven twelve thirteen")

    assert fragments[0] == "one two three four five six"
    assert " ".join(fragments) == "one two three four five six seven eight nine ten eleven twelve thirteen"
