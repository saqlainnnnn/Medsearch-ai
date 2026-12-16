"""
PII redaction for logs and traces.

Questions are free text and may contain identifiers a user typed in
("my MRN is 448812, born 03/04/1961"). Logs and traces are retained and
read by more people than the request itself, so identifiers are replaced
with typed placeholders before anything is written.

This is pattern-based: it catches structured identifiers (emails, phone
numbers, SSNs, card numbers, record numbers, dates of birth, IPs), not
names or free-text descriptions. It reduces exposure; it does not make
logs safe for PHI on its own.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Labelled identifiers first, so "MRN: 1234567" is not half-eaten by the
# phone or card patterns.
_MRN = re.compile(
    r"\b(?:MRN|medical record(?: number| no\.?)?|patient id)\s*[:#]?\s*[A-Za-z0-9-]{4,}",
    re.IGNORECASE,
)
_DOB = re.compile(
    r"\b(?:DOB|date of birth|born(?: on)?)\s*[:#]?\s*"
    r"(?:\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})",
    re.IGNORECASE,
)
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

# Separators are required, so plain numbers (durations, counts, index
# versions like 20261216T013300) are left alone.
_PHONE = re.compile(
    r"(?<![\w.])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)\s?|\d{2,4}[\s.-])\d{3,4}[\s.-]\d{3,4}(?![\w.])"
)
_CARD_CANDIDATE = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def _redact_card(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    if 13 <= len(digits) <= 19 and _luhn_ok(digits):
        return "[CARD]"
    return match.group(0)


_RULES: tuple[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...] = (
    (_EMAIL, "[EMAIL]"),
    (_MRN, "[MRN]"),
    (_DOB, "[DOB]"),
    (_SSN, "[SSN]"),
    (_CARD_CANDIDATE, _redact_card),
    (_PHONE, "[PHONE]"),
    (_IPV4, "[IP]"),
)


def redact(text: str) -> str:
    """Replace identifiers in `text` with typed placeholders."""
    for pattern, replacement in _RULES:
        text = pattern.sub(replacement, text)
    return text


def redact_data(data: Any) -> Any:
    """
    `redact` applied to every string in nested dicts, lists and tuples;
    other values are returned unchanged. Used as the trace mask.
    """
    if isinstance(data, str):
        return redact(data)
    if isinstance(data, dict):
        return {key: redact_data(value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return type(data)(redact_data(value) for value in data)
    return data
