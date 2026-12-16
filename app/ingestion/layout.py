"""
Layout-aware PDF loading: headings, paragraphs, running headers.

PyMuPDF reports every text span with its font size and flags. Within one
document, body text is the font size that covers the most characters;
a line is a heading when it is bold, short, and set larger than the body.
Heading levels come from ranking the heading sizes found in the
document, so each PDF gets its own scale (24/15/12 pt in one guideline,
14/12 pt in a survey report).

Lines repeated at the same height on many pages (running headers, page
numbers) are dropped: they carry no content and would otherwise be
glued onto the first and last chunk of every page.

Reading order is PyMuPDF's default, the same as ``page.get_text()``, so
page text keeps the words and order of the plain loader.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF

from app.ingestion.exceptions import PDFLoadError
from app.ingestion.loader import BaseDocumentLoader
from app.ingestion.models import ParsedPage, TextBlock

BOLD_FLAG = 16
HEADING_SIZE_RATIO = 1.08  # at least 8% larger than body text
MAX_HEADING_WORDS = 20
RUNNING_LINE_MIN_SHARE = 0.3  # repeated on 30% of pages → header/footer
RUNNING_LINE_MARGIN = 0.1  # top/bottom 10% of the page
CAPTION = re.compile(r"^(table|figure|fig\.|box|exhibit)\s+\d+", re.IGNORECASE)

# Standard back-matter titles. Often set in bold body text rather than a
# heading size, so a bold line matching one counts as a heading anyway.
BACK_MATTER = re.compile(
    r"^(references|bibliography|works cited|literature cited|resources|"
    r"additional resources|further reading|acknowledge?ments?|funding|"
    r"author contributions?|declaration of conflicting interests|"
    r"conflicts? of interest|ethical statement|orcid id)\s*:?$",
    re.IGNORECASE,
)
_LETTERS = re.compile(r"[A-Za-z]")
_DIGITS = re.compile(r"\d+")


@dataclass(slots=True)
class _Line:
    page: int
    y: float
    rel_y: float
    text: str
    size: float  # largest letter size, ignoring bullets and markers
    bold: bool
    block: int


def _line_style(spans: list[dict]) -> tuple[float, bool] | None:
    """
    Font size and boldness of a line, from its letter-bearing spans only
    (bullet glyphs and footnote markers often use other sizes).

    The size is the largest letter size, not an average: small-caps
    headings set their capitals larger than the rest ("E" 14 pt +
    "XECUTIVE" 11 pt), and an average would sink them to body size.
    """
    lettered = [s for s in spans if _LETTERS.search(s["text"])]
    if not lettered:
        return None
    size = max(s["size"] for s in lettered)
    bold = all(s["flags"] & BOLD_FLAG or "bold" in s["font"].lower() for s in lettered)
    return round(size, 1), bold


def _signature(text: str) -> str:
    """
    Running-line signature: digits replaced so "Page 3" == "Page 4".
    """
    return _DIGITS.sub("#", text.strip().lower())


class StructuredPDFLoader(BaseDocumentLoader):
    """
    Loads PDFs into pages of heading and paragraph blocks.
    """

    def _read_lines(self, pdf: fitz.Document) -> list[list[_Line]]:
        pages: list[list[_Line]] = []
        for page_number, page in enumerate(pdf, start=1):
            height = page.rect.height or 1.0
            lines: list[_Line] = []
            for block_no, block in enumerate(page.get_text("dict")["blocks"]):
                for line in block.get("lines", []):
                    text = "".join(s["text"] for s in line["spans"]).strip()
                    if not text:
                        continue
                    style = _line_style(line["spans"])
                    size, bold = style if style else (0.0, False)
                    y = line["bbox"][1]
                    lines.append(_Line(page_number, y, y / height, text, size, bold, block_no))
            pages.append(lines)
        return pages

    @staticmethod
    def _running_lines(pages: list[list[_Line]]) -> set[tuple[str, int]]:
        """
        (signature, rounded y) of lines in the page margins that repeat on
        many pages.
        """
        if len(pages) < 3:
            return set()
        seen: Counter[tuple[str, int]] = Counter()
        for lines in pages:
            keys = {
                (_signature(l.text), round(l.y))
                for l in lines
                if l.rel_y < RUNNING_LINE_MARGIN or l.rel_y > 1 - RUNNING_LINE_MARGIN
            }
            seen.update(keys)
        threshold = max(3, RUNNING_LINE_MIN_SHARE * len(pages))
        return {key for key, n in seen.items() if n >= threshold}

    @staticmethod
    def _body_size(pages: list[list[_Line]]) -> float:
        sizes: Counter[float] = Counter()
        for lines in pages:
            for l in lines:
                if l.size:
                    sizes[l.size] += len(l.text)
        return sizes.most_common(1)[0][0] if sizes else 0.0

    @staticmethod
    def _is_heading(line: _Line, body: float) -> bool:
        if line.bold and BACK_MATTER.match(line.text.strip()):
            return True
        words = line.text.split()
        return (
            line.bold
            and body > 0
            and line.size >= body * HEADING_SIZE_RATIO
            and len(words) <= MAX_HEADING_WORDS
            and _LETTERS.search(line.text) is not None
            and not line.text.rstrip().endswith(".")
            and not CAPTION.match(line.text)
            and line.text.count(",") <= 3  # author and affiliation lines
        )

    def _blocks(
        self,
        lines: list[_Line],
        heading_sizes: dict[float, int],
        body: float,
    ) -> list[TextBlock]:
        """
        Group a page's lines into blocks: consecutive heading lines of one
        size form one heading (wrapped titles); other lines are grouped by
        PyMuPDF block.
        """
        blocks: list[TextBlock] = []
        current: list[_Line] = []
        current_kind: str | None = None

        def flush() -> None:
            if not current:
                return
            if current_kind == "heading":
                blocks.append(
                    TextBlock(
                        text=" ".join(l.text for l in current),
                        kind="heading",
                        # Body-size back-matter titles get the deepest level.
                        level=heading_sizes.get(current[0].size, max(heading_sizes.values(), default=1)),
                    )
                )
            else:
                blocks.append(TextBlock(text="\n".join(l.text for l in current)))
            current.clear()

        for line in lines:
            kind = "heading" if self._is_heading(line, body) else "text"
            same_group = (
                current
                and kind == current_kind
                and (
                    (kind == "heading" and line.size == current[-1].size)
                    or (kind == "text" and line.block == current[-1].block)
                )
            )
            if not same_group:
                flush()
                current_kind = kind
            current.append(line)
        flush()

        return _merge_label_headings(blocks)

    def load(self, document_path: Path) -> list[ParsedPage]:
        if not document_path.exists():
            raise PDFLoadError(f"Document not found: {document_path}")

        try:
            pdf = fitz.open(document_path)
        except Exception as exc:
            raise PDFLoadError(f"Failed to open PDF: {document_path}") from exc

        try:
            pages = self._read_lines(pdf)
        except Exception as exc:
            raise PDFLoadError("Failed while extracting PDF pages.") from exc
        finally:
            pdf.close()

        running = self._running_lines(pages)
        pages = [
            [l for l in lines if (_signature(l.text), round(l.y)) not in running]
            for lines in pages
        ]

        body = self._body_size(pages)
        sizes = sorted(
            {
                l.size
                for lines in pages
                for l in lines
                if self._is_heading(l, body) and l.size >= body * HEADING_SIZE_RATIO
            },
            reverse=True,
        )
        heading_sizes = {size: level for level, size in enumerate(sizes, start=1)}

        parsed: list[ParsedPage] = []
        for page_number, lines in enumerate(pages, start=1):
            blocks = self._blocks(lines, heading_sizes, body)
            parsed.append(
                ParsedPage(
                    page_number=page_number,
                    text="\n\n".join(b.text for b in blocks),
                    blocks=blocks,
                )
            )
        return parsed


def _merge_label_headings(blocks: list[TextBlock]) -> list[TextBlock]:
    """
    Join a label heading ending in ":" with the heading that follows it,
    e.g. "PRINCIPLE 1:" + "Identify People with Undiagnosed Diabetes".
    The merged heading keeps the label's (higher) level.
    """
    merged: list[TextBlock] = []
    for block in blocks:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and previous.kind == "heading"
            and block.kind == "heading"
            and previous.text.rstrip().endswith(":")
        ):
            previous.text = f"{previous.text} {block.text}"
            continue
        merged.append(block)
    return merged
