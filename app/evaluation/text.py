"""
Text normalization and evidence matching.

Evaluation labels are verbatim quotes, not chunk IDs. A retrieved chunk
counts as relevant to a quote when the chunk contains enough of it,
measured as below. That keeps labels valid across re-chunking.

Matching rule
-------------
1. Normalize both texts: Unicode NFKC (turns ligatures like "ﬁ" into
   "fi"), straighten quotes and dashes, join words hyphenated across
   line breaks, lowercase, collapse whitespace.
2. Tokenize into words (\\w+).
3. Coverage = fraction of the quote's tokens that sit inside some
   N-gram (N = NGRAM) the chunk also contains. Quotes shorter than N
   must appear as a contiguous token sequence.
4. The chunk matches the quote when coverage >= MATCH_THRESHOLD and the
   chunk comes from the quote's document.

Why 0.6: a quote that crosses a chunk boundary is partly in each chunk.
At 0.6 the chunk holding most of it still counts. Requiring 5-grams to
match keeps unrelated chunks that merely share common words below the
threshold. Both values are recorded in every results file.
"""

from __future__ import annotations

import re
import unicodedata

NGRAM = 5
MATCH_THRESHOLD = 0.6

_HYPHEN_BREAK = re.compile(r"(\w)-\s*\n\s*(\w)")
_WS = re.compile(r"\s+")
_TOKEN = re.compile(r"\w+")
_TRANSLATE = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        "−": "-",
        " ": " ",
    }
)


def clean_text(text: str) -> str:
    """
    Light normalization that keeps case: NFKC, straight quotes, joined
    line-break hyphenation, single spaces. Used for text shown to people
    and LLMs, so quotes they copy can be matched later.
    """
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE)
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    return _WS.sub(" ", text).strip()


def normalize(text: str) -> str:
    """
    clean_text, lowercased.
    """
    return clean_text(text).lower()


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(normalize(text))


def _ngrams(toks: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _contains_sequence(haystack: list[str], needle: list[str]) -> bool:
    if not needle:
        return False
    n = len(needle)
    return any(haystack[i : i + n] == needle for i in range(len(haystack) - n + 1))


def coverage(chunk_text: str, quote: str, n: int = NGRAM) -> float:
    """
    Fraction of the quote's tokens covered by n-grams shared with the chunk.
    """
    quote_toks = tokens(quote)
    chunk_toks = tokens(chunk_text)

    if not quote_toks or not chunk_toks:
        return 0.0

    if len(quote_toks) < n:
        return 1.0 if _contains_sequence(chunk_toks, quote_toks) else 0.0

    chunk_grams = _ngrams(chunk_toks, n)
    covered = [False] * len(quote_toks)

    for i in range(len(quote_toks) - n + 1):
        if tuple(quote_toks[i : i + n]) in chunk_grams:
            for j in range(i, i + n):
                covered[j] = True

    return sum(covered) / len(quote_toks)


def text_contains_quote(text: str, quote: str) -> bool:
    """
    Exact containment after normalization (used to verify that a
    generated quote really appears on its page).
    """
    needle = normalize(quote)
    return bool(needle) and needle in normalize(text)


def matches_evidence(
    chunk_text: str,
    chunk_doc: str | None,
    evidence_doc: str,
    quote: str,
    threshold: float = MATCH_THRESHOLD,
) -> bool:
    """
    True when a chunk from `chunk_doc` contains enough of `quote`.
    """
    if chunk_doc is not None and chunk_doc != evidence_doc:
        return False
    return coverage(chunk_text, quote) >= threshold
