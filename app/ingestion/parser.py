from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from app.ingestion.exceptions import DocumentParseError
from app.ingestion.models import ParsedPage, TextBlock
from app.schemas.document import Document, DocumentMetadata, PageSpan, SectionSpan

PAGE_SEPARATOR = "\n\n"
BLOCK_SEPARATOR = "\n\n"


def _block_offsets(page: ParsedPage) -> list[tuple[int, TextBlock]]:
    """
    Offset of each block within page.text (blocks are joined by
    BLOCK_SEPARATOR, as the loader and cleaner build it).
    """
    offsets = []
    cursor = 0
    for block in page.blocks:
        start = page.text.find(block.text, cursor)
        if start == -1:
            raise DocumentParseError(
                f"Block not found in text of page {page.page_number}."
            )
        offsets.append((start, block))
        cursor = start + len(block.text)
    return offsets


def build_sections(
    headings: list[tuple[int, TextBlock]],
    content_length: int,
) -> list[SectionSpan]:
    """
    Sections from heading offsets. Each section runs from its heading to
    the next heading; its path is the chain of enclosing headings (each
    with a smaller level number than the one below it). Text before the
    first heading belongs to no section.
    """
    sections: list[SectionSpan] = []
    stack: list[tuple[int, str]] = []  # (level, title)

    for i, (start, block) in enumerate(headings):
        level = block.level or 1
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, block.text))
        end = headings[i + 1][0] if i + 1 < len(headings) else content_length
        sections.append(
            SectionSpan(
                title=block.text,
                level=level,
                path=[title for _, title in stack],
                start_char=start,
                end_char=end,
            )
        )

    return sections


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
            headings: list[tuple[int, TextBlock]] = []  # (offset, block)
            cursor = 0

            for page in pages:
                # Blank pages (covers, separators) get no span and add no
                # separator, so the joined text has no runs of empty lines.
                if not page.text:
                    continue

                if parts:
                    parts.append(PAGE_SEPARATOR)
                    cursor += len(PAGE_SEPARATOR)

                headings += [
                    (cursor + offset, block)
                    for offset, block in _block_offsets(page)
                    if block.kind == "heading"
                ]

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
                sections=build_sections(headings, len(content)),
                word_count=len(content.split()),
            )

        except Exception as exc:
            raise DocumentParseError(
                f"Failed to parse document: {document_path}"
            ) from exc
