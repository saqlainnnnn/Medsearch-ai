"""
Parsing of inline [n] citation markers in generated answers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# A bracket holding numbers separated by commas/semicolons, or ranges:
# [1], [1, 3], [2-4], [1; 5]. Brackets with other text ("[see above]") are ignored.
_MARKER = re.compile(r"\[\s*(\d+(?:\s*(?:,|;|-|–)\s*\d+)*)\s*\]")
_RANGE = re.compile(r"(\d+)\s*[-–]\s*(\d+)")

# Reasoning models (e.g. Qwen3) may emit their chain of thought in the
# response. Markers inside it are not citations, and the reasoning is
# not part of the answer.
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK = re.compile(r"<think>.*", re.DOTALL | re.IGNORECASE)

# Bound on range expansion, so a typo like [1-9999] can't blow up.
_MAX_RANGE = 50


@dataclass(frozen=True)
class CitationParse:
    """
    Result of scanning an answer for citation markers.

    `used` lists the valid context numbers in order of first appearance,
    without duplicates. `invalid` lists numbers outside 1..n_contexts.
    """

    used: list[int] = field(default_factory=list)
    invalid: list[int] = field(default_factory=list)


def strip_reasoning(text: str) -> str:
    """
    Remove <think>...</think> blocks (and a trailing unclosed one).
    """
    text = _THINK_BLOCK.sub("", text)
    text = _UNCLOSED_THINK.sub("", text)
    return text.strip()


def _expand(group: str) -> list[int]:
    numbers: list[int] = []

    for part in re.split(r"\s*[,;]\s*", group):
        match = _RANGE.fullmatch(part.strip())

        if match:
            start, end = int(match.group(1)), int(match.group(2))
            if start <= end and end - start <= _MAX_RANGE:
                numbers.extend(range(start, end + 1))
            else:
                numbers.extend([start, end])
        elif part.strip().isdigit():
            numbers.append(int(part))

    return numbers


def parse_citations(
    text: str,
    n_contexts: int,
) -> CitationParse:
    """
    Find the context numbers cited in `text`.

    Parameters
    ----------
    text : str
        Generated answer, already stripped of reasoning.
    n_contexts : int
        Number of contexts in the prompt; valid markers are 1..n_contexts.
    """
    used: list[int] = []
    invalid: list[int] = []

    for match in _MARKER.finditer(text):
        for number in _expand(match.group(1)):
            if 1 <= number <= n_contexts:
                if number not in used:
                    used.append(number)
            elif number not in invalid:
                invalid.append(number)

    return CitationParse(used=used, invalid=invalid)
