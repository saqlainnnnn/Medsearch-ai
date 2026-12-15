from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from app.ingestion.exceptions import DocumentParseError
from app.ingestion.models import ParsedPage
from app.schemas.document import Document, DocumentMetadata, PageSpan

PAGE_SEPARATOR = "\n\n"


class BaseDocumentParser(ABC):
    """
    Base interface for document parsers.
    """

    @abstractmethod
    def parse(
        self,
        pages: list[ParsedPage],
        document_path: Path,
    ) -> Document:
        """
        Parse extracted pages into a Document.
        """
        raise NotImplementedError


class MedicalDocumentParser(BaseDocumentParser):
    """
    Converts cleaned PDF pages into a validated Document.

    The pages are joined into one string so chunks can cross page
    boundaries. Each page's character range is recorded in
    ``Document.pages`` so every chunk can be traced back to its page(s).
    """

    def parse(
        self,
        pages: list[ParsedPage],
        document_path: Path,
    ) -> Document:
        """
        Build a Document object from cleaned pages.
        """

        if not pages:
            raise DocumentParseError("No pages were provided for parsing.")

        try:
            parts: list[str] = []
            spans: list[PageSpan] = []
            cursor = 0

            for page in pages:
                # Blank pages (covers, separators) get no span and add no
                # separator, so the joined text has no runs of empty lines.
                if not page.text:
                    continue

                if parts:
                    parts.append(PAGE_SEPARATOR)
                    cursor += len(PAGE_SEPARATOR)

                spans.append(
                    PageSpan(
                        page_number=page.page_number,
                        start_char=cursor,
                        end_char=cursor + len(page.text),
                    )
                )
                parts.append(page.text)
                cursor += len(page.text)

            content = "".join(parts)

            metadata = DocumentMetadata(
                title=document_path.stem,
                source=document_path.name,
            )

            return Document(
                metadata=metadata,
                content=content,
                pages=spans,
                word_count=len(content.split()),
            )

        except Exception as exc:
            raise DocumentParseError(
                f"Failed to parse document: {document_path}"
            ) from exc
