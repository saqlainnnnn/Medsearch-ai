"""
Passage sampling for dataset generation.

Passages come from the cleaned PDF page text, never from index chunks,
so generated labels don't depend on the chunker being evaluated.

Sampling is stratified on two levels:
1. Across documents: proportional to eligible pages, with a floor
   (`min_doc_share`) so a short document still gets enough questions to
   report on.
2. Within a document: the eligible pages are cut into equal strata in
   page order and one page is drawn from each, so questions cover the
   whole document instead of clustering at the start.
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from app.evaluation.text import clean_text
from app.ingestion.cleaner import BaseTextCleaner
from app.ingestion.loader import BaseDocumentLoader

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(\[])")
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_REF_MARKERS = re.compile(r"\bet al\b|\bdoi\b|\bpmid\b|\bvol\.|\bpp\.", re.IGNORECASE)
_DOT_LEADER = re.compile(r"\.{4,}|(?:\. ){4,}")
_NUMBER = re.compile(r"\d")


@dataclass(frozen=True)
class PageText:
    doc: str  # title = file stem, matches Chunk.source_title
    page: int
    text: str  # clean_text() of the page
    raw: str = field(repr=False, default="")

    @property
    def words(self) -> int:
        return len(self.text.split())


@dataclass(frozen=True)
class Passage:
    id: str
    doc: str
    page: int
    text: str

    @property
    def numeric_density(self) -> float:
        words = self.text.split()
        if not words:
            return 0.0
        return sum(1 for w in words if _NUMBER.search(w)) / len(words)


def load_pages(
    paths: Sequence[Path],
    loader: BaseDocumentLoader,
    cleaner: BaseTextCleaner,
) -> list[PageText]:
    """
    Load and clean every page with the same loader and cleaner used by
    ingestion, so page text matches what gets indexed.
    """
    pages: list[PageText] = []
    for path in paths:
        for page in cleaner.clean(loader.load(path)):
            pages.append(
                PageText(doc=path.stem, page=page.page_number, text=clean_text(page.text), raw=page.text)
            )
    return pages


def is_eligible(page: PageText, min_words: int = 120) -> bool:
    """
    Skip pages that make poor question sources: near-empty pages, tables
    of contents, and reference lists.
    """
    if page.words < min_words:
        return False

    if _DOT_LEADER.search(page.raw or page.text):
        return False

    per_100 = 100 / page.words
    if (len(_YEAR.findall(page.text)) + 2 * len(_REF_MARKERS.findall(page.text))) * per_100 > 4:
        return False

    lines = [line.strip() for line in (page.raw or "").splitlines() if line.strip()]
    if lines and sum(1 for line in lines if re.search(r"\d+$", line)) / len(lines) > 0.5:
        return False

    return True


def allocate(
    weights: dict[str, int],
    total: int,
    min_share: float,
) -> dict[str, int]:
    """
    Split `total` across keys in proportion to `weights`, giving each key
    at least floor(total * min_share). Sums exactly to `total`.
    """
    keys = sorted(k for k, w in weights.items() if w > 0)
    if not keys or total <= 0:
        return {k: 0 for k in weights}

    floor = min(math.floor(total * min_share), total // len(keys))
    remaining = total - floor * len(keys)
    weight_sum = sum(weights[k] for k in keys)

    exact = {k: remaining * weights[k] / weight_sum for k in keys}
    counts = {k: floor + math.floor(exact[k]) for k in keys}

    # Largest remainder method for the leftover units.
    leftover = total - sum(counts.values())
    for k in sorted(keys, key=lambda k: exact[k] - math.floor(exact[k]), reverse=True)[:leftover]:
        counts[k] += 1

    return {k: counts.get(k, 0) for k in weights}


def passage_from_page(
    page: PageText,
    rng: random.Random,
    min_words: int = 70,
    max_words: int = 180,
) -> str:
    """
    A window of whole sentences (min_words..max_words) at a random
    position on the page. Falls back to a word window when the page has
    no usable sentence boundaries (tables, lists).
    """
    sentences = [s for s in _SENTENCE_SPLIT.split(page.text) if s.strip()]

    if len(sentences) >= 2 and max(len(s.split()) for s in sentences) <= max_words:
        start = rng.randrange(len(sentences))
        # Back up if starting here can't reach min_words.
        while start > 0 and sum(len(s.split()) for s in sentences[start:]) < min_words:
            start -= 1
        window: list[str] = []
        words = 0
        for sentence in sentences[start:]:
            n = len(sentence.split())
            if words + n > max_words and words >= min_words:
                break
            window.append(sentence)
            words += n
            if words >= min_words and rng.random() < 0.5:
                break
        return " ".join(window)

    words_list = page.text.split()
    length = min(len(words_list), max_words)
    start = rng.randrange(max(1, len(words_list) - length + 1))
    return " ".join(words_list[start : start + length])


def sample_passages(
    pages: Sequence[PageText],
    total: int,
    rng: random.Random,
    min_doc_share: float = 0.08,
) -> list[Passage]:
    """
    Sample `total` passages, stratified by document and page position.
    """
    eligible: dict[str, list[PageText]] = {}
    for page in pages:
        if is_eligible(page):
            eligible.setdefault(page.doc, []).append(page)

    for doc_pages in eligible.values():
        doc_pages.sort(key=lambda p: p.page)

    counts = allocate({doc: len(p) for doc, p in eligible.items()}, total, min_doc_share)

    passages: list[Passage] = []
    for doc in sorted(eligible):
        doc_pages = eligible[doc]
        n = counts[doc]
        for i in range(n):
            # Stratum i covers an equal slice of the document's pages. When
            # n exceeds the page count, strata repeat pages; the random
            # window keeps the passages different.
            lo = math.floor(i * len(doc_pages) / n)
            hi = max(lo + 1, math.floor((i + 1) * len(doc_pages) / n))
            page = doc_pages[rng.randrange(lo, hi)]
            passages.append(
                Passage(
                    id=f"{doc}:p{page.page}:{i}",
                    doc=doc,
                    page=page.page,
                    text=passage_from_page(page, rng),
                )
            )

    return passages


def page_lookup(pages: Sequence[PageText]) -> dict[tuple[str, int], PageText]:
    return {(p.doc, p.page): p for p in pages}
