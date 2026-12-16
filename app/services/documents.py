"""
Source documents for display: the list of indexed PDFs, and a rendered
page image with a passage highlighted, so a citation can be checked
against the original page.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from uuid import UUID

import fitz

from app.schemas.index import IndexedDocument, IndexManifest

# Render resolution: 1.6x of 72 dpi is sharp on a laptop screen and
# keeps a page PNG around 150-300 KB.
ZOOM = 1.6
HIGHLIGHT_RGB = (1.0, 0.85, 0.2)
MAX_HIGHLIGHT_CHARS = 4000
FRAGMENT_WORDS = 6
CACHE_PAGES = 64


class DocumentNotFoundError(LookupError):
    pass


def highlight_fragments(text: str, words_per_fragment: int = FRAGMENT_WORDS) -> list[str]:
    """
    Short consecutive word runs of `text`, each searched on the page on
    its own. Chunk text went through cleaning (de-hyphenation, joined
    lines), so the whole passage rarely matches the PDF verbatim, but
    short runs mostly do; together they cover the passage.
    """
    words = re.sub(r"\s+", " ", text[:MAX_HIGHLIGHT_CHARS]).strip().split(" ")
    fragments: list[list[str]] = []
    for i in range(0, len(words), words_per_fragment):
        run = words[i : i + words_per_fragment]
        # A one- or two-word run would match all over the page; attach it
        # to the previous run, which it directly follows.
        if len(run) < 3 and fragments:
            fragments[-1].extend(run)
        else:
            fragments.append(run)
    return [" ".join(run) for run in fragments if any(run)]


class DocumentService:
    def __init__(self, source_dir: Path, manifest: IndexManifest | None) -> None:
        self._source_dir = Path(source_dir)
        self._manifest = manifest
        self._cache: OrderedDict[tuple, bytes] = OrderedDict()
        self._lock = Lock()

    def documents(self) -> list[IndexedDocument]:
        return list(self._manifest.documents) if self._manifest else []

    def _document(self, document_id: UUID) -> tuple[IndexedDocument, Path]:
        for doc in self.documents():
            if doc.document_id == document_id:
                path = self._source_dir / doc.source
                if not path.is_file():
                    raise DocumentNotFoundError(f"Source file for {doc.title!r} is not available.")
                return doc, path
        raise DocumentNotFoundError(f"No indexed document {document_id}.")

    def render_page(self, document_id: UUID, page_number: int, highlight: str | None = None) -> bytes:
        """
        PNG of a 1-based page, with `highlight` text marked.

        Raises
        ------
        DocumentNotFoundError
            Unknown document, missing source file or page out of range.
        """
        doc, path = self._document(document_id)
        if not 1 <= page_number <= doc.page_count:
            raise DocumentNotFoundError(f"{doc.title!r} has pages 1-{doc.page_count}.")

        key = (str(document_id), page_number, highlight or "")
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]

        with fitz.open(path) as pdf:
            page = pdf[page_number - 1]
            if highlight:
                for fragment in highlight_fragments(highlight):
                    for quad in page.search_for(fragment, quads=True):
                        annot = page.add_highlight_annot(quad)
                        annot.set_colors(stroke=HIGHLIGHT_RGB)
                        annot.update()
            png = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), annots=True).tobytes("png")

        with self._lock:
            self._cache[key] = png
            while len(self._cache) > CACHE_PAGES:
                self._cache.popitem(last=False)
        return png
