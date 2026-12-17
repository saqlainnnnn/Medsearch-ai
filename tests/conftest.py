import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.ingestion.models import ParsedPage
from app.schemas.document import Chunk, Document, DocumentMetadata


# -----------------------------
# Integration marker
# -----------------------------

def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--integration",
        action="store_true",
        default=False,
        help="Run tests marked integration (model downloads, network).",
    )


def pytest_collection_modifyitems(
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    # Integration tests also run when selected explicitly with -m.
    if config.getoption("--integration") or "integration" in (
        config.getoption("markexpr") or ""
    ):
        return

    skip = pytest.mark.skip(reason="integration test; use --integration to run")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip)


# -----------------------------
# Token counting
# -----------------------------

class WhitespaceTokenCounter:
    """
    Deterministic TokenCounter for unit tests: one token per
    whitespace-separated word. No model download.
    """

    tokenizer_name = "whitespace-test"

    def count_tokens(self, text: str) -> int:
        return len(text.split())


@pytest.fixture
def token_counter() -> WhitespaceTokenCounter:
    return WhitespaceTokenCounter()


# -----------------------------
# Schema fixtures
# -----------------------------

@pytest.fixture
def sample_metadata() -> DocumentMetadata:
    return DocumentMetadata(
        title="Test Medical Document",
        authors=["John Doe"],
        journal="Medical Journal",
        publication_year=2024,
        source="WHO",
        keywords=["medicine"],
    )


@pytest.fixture
def sample_document(sample_metadata: DocumentMetadata) -> Document:
    return Document(
        metadata=sample_metadata,
        content="This is a sample medical document.",
        word_count=6,
    )


@pytest.fixture
def sample_chunk(sample_document: Document) -> Chunk:
    return Chunk(
        document_id=sample_document.document_id,
        chunk_index=0,
        content="This is a sample chunk.",
        token_count=6,
    )


# -----------------------------
# Ingestion fixtures
# -----------------------------

@pytest.fixture
def sample_pdf_path() -> Path:
    return Path("data/raw/Guiding-Principles.pdf")


@pytest.fixture
def sample_pages() -> list[ParsedPage]:
    return [
        ParsedPage(
            page_number=1,
            text="This is page one.",
        ),
        ParsedPage(
            page_number=2,
            text="This is page two.",
        ),
    ]


@pytest.fixture
def dirty_pages() -> list[ParsedPage]:
    return [
        ParsedPage(
            page_number=1,
            text="\tThis    is   page one.\n\n\n",
        ),
        ParsedPage(
            page_number=2,
            text="   Another\t\tpage.\n\n\n\nText   here.   ",
        ),
    ]

@pytest.fixture
def recording_tracer():
    """Install an in-memory tracer as the process tracer for one test."""
    from app.observability.tracing import set_tracer
    from tests.observability.fakes import RecordingTracer

    tracer = RecordingTracer()
    previous = set_tracer(tracer)
    yield tracer
    set_tracer(previous)
