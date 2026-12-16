from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

BlockKind = Literal["heading", "text"]


@dataclass(slots=True)
class TextBlock:
    """
    A paragraph or heading on a page, in reading order.

    `level` ranks headings by font size within the document: 1 is the
    largest heading style. None for body text.
    """

    text: str
    kind: BlockKind = "text"
    level: int | None = None


@dataclass(slots=True)
class ParsedPage:
    """
    Represents a single page extracted from a PDF.

    `blocks` is filled by layout-aware loaders; `text` is always the
    page's full text (the blocks joined by blank lines when present).
    """

    page_number: int
    text: str
    blocks: list[TextBlock] = field(default_factory=list)
