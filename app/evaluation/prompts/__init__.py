"""
Versioned prompt templates for evaluation.

Prompts are files, so a change shows up in diffs and in the SHA-256
recorded with every result. Never edit a released version: add a new
file (e.g. judge_answer_v2.txt) and point the code at it.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

PROMPT_DIR = Path(__file__).parent


@dataclass(frozen=True)
class PromptTemplate:
    name: str
    text: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def render(self, **values: object) -> str:
        return self.text.format(**values)


def load_prompt(name: str) -> PromptTemplate:
    """
    Load e.g. load_prompt("judge_answer_v1").
    """
    path = PROMPT_DIR / f"{name}.txt"
    return PromptTemplate(name=name, text=path.read_text(encoding="utf-8"))
