from pathlib import Path

import pytest

from app.ingestion.exceptions import DocumentParseError
from app.ingestion.models import ParsedPage
from app.ingestion.parser import MedicalDocumentParser
from app.schemas.document import Document


def test_parse_single_page() -> None:
    parser = MedicalDocumentParser()

    pages = [
        ParsedPage(
            page_number=1,
            text="This is a medical document.",
        )
    ]

    document = parser.parse(
        pages=pages,
        document_path=Path("diabetes.pdf"),
    )

    assert isinstance(document, Document)
    assert document.content == "This is a medical document."


def test_parse_multiple_pages() -> None:
    parser = MedicalDocumentParser()

    pages = [
        ParsedPage(1, "Page one."),
        ParsedPage(2, "Page two."),
    ]

    document = parser.parse(
        pages=pages,
        document_path=Path("diabetes.pdf"),
    )

    assert document.content == "Page one.\n\nPage two."


def test_word_count() -> None:
    parser = MedicalDocumentParser()

    pages = [
        ParsedPage(
            page_number=1,
            text="one two three four",
        )
    ]

    document = parser.parse(
        pages=pages,
        document_path=Path("test.pdf"),
    )

    assert document.word_count == 4


def test_document_title() -> None:
    parser = MedicalDocumentParser()

    document = parser.parse(
        pages=[ParsedPage(1, "Hello")],
        document_path=Path("covid_guidelines.pdf"),
    )

    assert document.metadata.title == "covid_guidelines"


def test_document_source() -> None:
    parser = MedicalDocumentParser()

    document = parser.parse(
        pages=[ParsedPage(1, "Hello")],
        document_path=Path("covid_guidelines.pdf"),
    )

    assert document.metadata.source == "covid_guidelines.pdf"


def test_empty_pages_raise_error() -> None:
    parser = MedicalDocumentParser()

    with pytest.raises(
        DocumentParseError,
        match="No pages were provided",
    ):
        parser.parse(
            pages=[],
            document_path=Path("test.pdf"),
        )


def test_created_document_is_valid() -> None:
    parser = MedicalDocumentParser()

    document = parser.parse(
        pages=[ParsedPage(1, "Medical document text.")],
        document_path=Path("paper.pdf"),
    )

    assert isinstance(document.document_id, object)
    assert document.language == "en"
    assert document.created_at is not None

def test_page_spans_map_back_to_page_text() -> None:
    parser = MedicalDocumentParser()
    pages = [
        ParsedPage(1, "First page text."),
        ParsedPage(2, "Second page."),
        ParsedPage(3, "Third."),
    ]

    document = parser.parse(pages=pages, document_path=Path("doc.pdf"))

    assert [span.page_number for span in document.pages] == [1, 2, 3]
    for span, page in zip(document.pages, pages, strict=True):
        assert document.content[span.start_char:span.end_char] == page.text


def test_empty_pages_get_no_span_and_keep_numbering() -> None:
    parser = MedicalDocumentParser()
    pages = [
        ParsedPage(1, "Cover."),
        ParsedPage(2, ""),
        ParsedPage(3, "Body."),
    ]

    document = parser.parse(pages=pages, document_path=Path("doc.pdf"))

    assert document.content == "Cover.\n\nBody."
    assert [span.page_number for span in document.pages] == [1, 3]
    assert document.pages_for_range(8, 13) == (3, 3)


def test_document_with_only_empty_pages_raises() -> None:
    parser = MedicalDocumentParser()

    with pytest.raises(DocumentParseError):
        parser.parse(
            pages=[ParsedPage(1, ""), ParsedPage(2, "")],
            document_path=Path("scanned.pdf"),
        )


def test_pages_for_range_spanning_separator() -> None:
    parser = MedicalDocumentParser()
    document = parser.parse(
        pages=[ParsedPage(1, "aaaa"), ParsedPage(2, "bbbb")],
        document_path=Path("doc.pdf"),
    )

    # "aa\n\nbb" covers the end of page 1, the separator and the start of page 2.
    assert document.pages_for_range(2, 8) == (1, 2)
    # Only the separator: on no page.
    assert document.pages_for_range(4, 6) == (None, None)
