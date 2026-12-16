"""
Section-aware chunking with parent passages.

The recursive chunker treats a document as one stream of text, so a
chunk can start in the middle of one topic and end in the next, and
nothing in the chunk says which topic it belongs to. This chunker uses
the sections found by the layout-aware loader:

1. Chunks never cross a section boundary.
2. Back-matter sections (references, resources, acknowledgments) are
   skipped: lists of citations match many queries lexically and answer
   none of them.
3. A section too small to stand alone (typically a heading followed
   directly by its first subsection) is merged into the next one.
4. Each section is split into parent passages (~1024 tokens), and each
   parent into child chunks (~256 tokens). Children are what gets
   indexed. Parents are stored for parent-child retrieval: search on
   small, precise children, then hand the LLM the larger passage around
   each hit.
5. Each child carries a context header, "<title> > <section path>",
   prepended at indexing time only, so a chunk that never names its
   topic ("Screen every 3 years.") is still found by it.

Without sections (no headings detected), the whole document is one
section and this behaves like the recursive chunker plus parents.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from uuid import UUID

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.chunking.base import BaseChunker, TokenCounter
from app.chunking.exceptions import ChunkingError
from app.chunking.offsets import locate_pieces
from app.ingestion.layout import BACK_MATTER
from app.schemas.document import Chunk, Document
from app.schemas.index import ChunkerConfig

SEPARATORS = ["\n\n", "\n", ". ", " ", ""]
PATH_SEPARATOR = " > "
CONTEXT_PATH_LEVELS = 2  # title + the two innermost headings
DOT_LEADER = re.compile(r"\.{5,}|(\. ){4,}")
TOC_TITLE = re.compile(r"^(table of contents|contents|list of (tables|figures|boxes|exhibits))\s*$", re.IGNORECASE)
MAX_DOT_LEADER_SHARE = 0.3


@dataclass(slots=True)
class _Unit:
    start: int
    end: int
    path: list[str]


class SectionAwareChunker(BaseChunker):
    """
    Splits a Document along its sections into child chunks and parent
    passages. See the module docstring.
    """

    def __init__(
        self,
        token_counter: TokenCounter,
        chunk_size: int = 256,
        chunk_overlap: int = 32,
        parent_size: int = 1024,
        min_section_tokens: int = 48,
        skip_back_matter: bool = True,
        contextual_headers: bool = True,
        skip_pattern: re.Pattern[str] = BACK_MATTER,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size.")
        if parent_size < chunk_size:
            raise ValueError("parent_size must be >= chunk_size.")

        self._counter = token_counter
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._parent_size = parent_size
        self._min_section_tokens = min_section_tokens
        self._skip_back_matter = skip_back_matter
        self._contextual_headers = contextual_headers
        self._skip_pattern = skip_pattern

        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=token_counter.count_tokens,
            separators=SEPARATORS,
        )
        self._parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_size,
            chunk_overlap=0,
            length_function=token_counter.count_tokens,
            separators=SEPARATORS,
        )

    @property
    def config(self) -> ChunkerConfig:
        return ChunkerConfig(
            name=type(self).__name__,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
            unit="tokens",
            tokenizer=self._counter.tokenizer_name,
            options={
                "parent_size": self._parent_size,
                "min_section_tokens": self._min_section_tokens,
                "skip_back_matter": self._skip_back_matter,
                "contextual_headers": self._contextual_headers,
            },
        )

    # -----------------------------------------------------------------
    # Sections → units
    # -----------------------------------------------------------------

    def _is_back_matter(self, path: list[str]) -> bool:
        return self._skip_back_matter and any(
            self._skip_pattern.match(title.strip()) for title in path
        )

    @staticmethod
    def _is_navigation(path: list[str], text: str) -> bool:
        """
        Tables of contents and lists of tables/figures: recognised by
        title, or by most lines ending in dot leaders when the heading
        wasn't detected.
        """
        if path and TOC_TITLE.match(path[-1].strip()):
            return True
        lines = [line for line in text.splitlines() if line.strip()]
        if len(lines) < 3:
            return False
        return sum(bool(DOT_LEADER.search(l)) for l in lines) / len(lines) > MAX_DOT_LEADER_SHARE

    def _skipped(self, unit: _Unit, content: str) -> bool:
        return self._is_back_matter(unit.path) or self._is_navigation(
            unit.path, content[unit.start : unit.end]
        )

    def units(self, document: Document) -> list[_Unit]:
        """
        Contiguous text ranges to chunk, after skipping back matter and
        merging small sections forward.
        """
        content = document.content
        sections = document.sections

        raw: list[_Unit] = []
        if not sections:
            raw.append(_Unit(0, len(content), []))
        else:
            if sections[0].start_char > 0:
                raw.append(_Unit(0, sections[0].start_char, []))
            raw += [_Unit(s.start_char, s.end_char, list(s.path)) for s in sections]

        raw = [
            u for u in raw
            if content[u.start : u.end].strip() and not self._skipped(u, content)
        ]

        units: list[_Unit] = []
        pending: _Unit | None = None
        for unit in raw:
            if pending is not None:
                if pending.end == unit.start:
                    unit = _Unit(pending.start, unit.end, unit.path)
                else:
                    units.append(pending)
                pending = None
            text = content[unit.start : unit.end]
            if self._counter.count_tokens(text) < self._min_section_tokens:
                pending = unit
            else:
                units.append(unit)
        if pending is not None:
            if units and units[-1].end == pending.start:
                units[-1] = _Unit(units[-1].start, pending.end, units[-1].path)
            else:
                units.append(pending)
        return units

    # -----------------------------------------------------------------
    # Chunking
    # -----------------------------------------------------------------

    def _context(self, document: Document, path: list[str]) -> str | None:
        if not self._contextual_headers:
            return None
        return PATH_SEPARATOR.join([document.metadata.title, *path[-CONTEXT_PATH_LEVELS:]])

    def _make_chunk(
        self,
        document: Document,
        text: str,
        start: int,
        index: int,
        path: list[str],
        parent_id: UUID | None = None,
    ) -> Chunk:
        page_start, page_end = document.pages_for_range(start, start + len(text))
        return Chunk(
            document_id=document.document_id,
            chunk_index=index,
            content=text,
            source_title=document.metadata.title,
            page_number=page_start,
            page_end=page_end,
            section=PATH_SEPARATOR.join(path) or None,
            context=self._context(document, path),
            parent_id=parent_id,
            token_count=self._counter.count_tokens(text),
        )

    def _merge_small(
        self,
        pieces: list[tuple[int, str]],
        content: str,
    ) -> list[tuple[int, str]]:
        """
        Fold pieces smaller than min_section_tokens into a neighbour (the
        next one, or the previous one for the last piece). Splitters leave
        such scraps: a heading cut off from a table too large to join it,
        a closing line. As chunks they match nothing useful.
        """
        def span(a: tuple[int, str], b: tuple[int, str]) -> tuple[int, str]:
            return a[0], content[a[0] : b[0] + len(b[1])]

        def small(piece: tuple[int, str]) -> bool:
            return self._counter.count_tokens(piece[1]) < self._min_section_tokens

        merged: list[tuple[int, str]] = []
        carry: tuple[int, str] | None = None
        for piece in pieces:
            if carry is not None:
                piece = span(carry, piece)
                carry = None
            if small(piece):
                carry = piece
            else:
                merged.append(piece)
        if carry is not None:
            if merged:
                merged[-1] = span(merged[-1], carry)
            else:
                merged.append(carry)
        return merged

    def chunk_with_parents(self, document: Document) -> tuple[list[Chunk], list[Chunk]]:
        """
        Returns (children, parents). Each child's parent_id is the
        chunk_id of the parent it was cut from.
        """
        try:
            children: list[Chunk] = []
            parents: list[Chunk] = []
            content = document.content

            for unit in self.units(document):
                unit_text = content[unit.start : unit.end]
                parent_pieces = self._merge_small(
                    locate_pieces(
                        self._parent_splitter.split_text(unit_text), unit_text, unit.start
                    ),
                    content,
                )
                for p_start, p_text in parent_pieces:
                    parent = self._make_chunk(
                        document, p_text, p_start, len(parents), unit.path
                    )
                    parents.append(parent)

                    child_pieces = self._merge_small(
                        locate_pieces(
                            self._child_splitter.split_text(p_text), p_text, p_start
                        ),
                        content,
                    )
                    for c_start, c_text in child_pieces:
                        children.append(
                            self._make_chunk(
                                document,
                                c_text,
                                c_start,
                                len(children),
                                unit.path,
                                parent_id=parent.chunk_id,
                            )
                        )

            return children, parents

        except ChunkingError:
            raise
        except Exception as exc:
            raise ChunkingError("Failed to chunk document.") from exc

    def chunk(self, document: Document) -> list[Chunk]:
        return self.chunk_with_parents(document)[0]
