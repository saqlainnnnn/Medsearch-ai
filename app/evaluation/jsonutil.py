"""
Robust extraction of JSON objects from LLM output.
"""

from __future__ import annotations

import json
import re
from typing import Any

from app.services.citations import strip_reasoning

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


class JSONExtractionError(ValueError):
    """
    Raised when no JSON object can be parsed from model output.
    """


def extract_json_object(text: str) -> dict[str, Any]:
    """
    Parse the first JSON object in `text`.

    Handles, in order: plain JSON, ```json fences, and JSON surrounded by
    prose or reasoning (<think> blocks are stripped first). A bare
    top-level array (models sometimes drop the {"items": ...} wrapper)
    comes back as {"items": [...]}.
    """
    text = strip_reasoning(text) or text

    candidates = [text.strip()]
    candidates += [m.strip() for m in _FENCE.findall(text)]

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(value, dict):
            return value
        if isinstance(value, list) and value and all(isinstance(v, dict) for v in value):
            return {"items": value}

    raise JSONExtractionError(f"No JSON object found in model output: {text[:200]!r}")
