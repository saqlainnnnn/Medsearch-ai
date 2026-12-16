"""
Human review of generated candidates, and freezing the reviewed set.

Decisions live in a JSON file keyed by example id, saved after every
decision, so a review session can stop and resume at any point and the
file itself documents what was dropped and why.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.evaluation import EvalExample

EDITABLE_FIELDS = ("question", "reference_answer", "difficulty")


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["keep", "drop"]
    reason: str = ""
    edits: dict[str, str] = Field(default_factory=dict)


class ReviewLog(BaseModel):
    """
    All decisions made so far, keyed by example id.
    """

    model_config = ConfigDict(extra="forbid")

    decisions: dict[str, Decision] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> ReviewLog:
        if not path.is_file():
            return cls()
        return cls.model_validate_json(path.read_text(encoding="utf-8"))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)

    def decide(
        self,
        example_id: str,
        action: Literal["keep", "drop"],
        reason: str = "",
        edits: dict[str, str] | None = None,
    ) -> None:
        bad = set(edits or {}) - set(EDITABLE_FIELDS)
        if bad:
            raise ValueError(f"Cannot edit {sorted(bad)}; editable: {EDITABLE_FIELDS}")
        self.decisions[example_id] = Decision(action=action, reason=reason, edits=edits or {})

    def pending(self, candidates: Sequence[EvalExample]) -> list[EvalExample]:
        return [c for c in candidates if c.id not in self.decisions]


def apply_decisions(
    candidates: Sequence[EvalExample],
    log: ReviewLog,
) -> tuple[list[EvalExample], dict[str, Any]]:
    """
    Kept examples with edits applied, plus review statistics.

    Raises ValueError if the log names ids that are not candidates
    (usually a log from a different candidate file).
    """
    by_id = {c.id: c for c in candidates}
    unknown = set(log.decisions) - set(by_id)
    if unknown:
        raise ValueError(f"Decisions for unknown ids: {sorted(unknown)[:5]}")

    kept: list[EvalExample] = []
    dropped_by_type: Counter[str] = Counter()
    drop_reasons: Counter[str] = Counter()
    edited = 0

    for candidate in candidates:
        decision = log.decisions.get(candidate.id)
        if decision is None:
            continue
        if decision.action == "drop":
            dropped_by_type[candidate.type.value] += 1
            drop_reasons[decision.reason or "unspecified"] += 1
            continue
        example = candidate
        if decision.edits:
            edited += 1
            example = EvalExample.model_validate(
                {**candidate.model_dump(), **decision.edits,
                 "meta": {**candidate.meta, "edited_fields": sorted(decision.edits)}}
            )
        example = example.model_copy(update={"meta": {**example.meta, "reviewed": True}})
        kept.append(example)

    stats = {
        "candidates": len(candidates),
        "decided": len(log.decisions),
        "undecided": len(candidates) - len(log.decisions),
        "kept": len(kept),
        "edited": edited,
        "dropped": sum(dropped_by_type.values()),
        "kept_by_type": dict(Counter(e.type.value for e in kept)),
        "dropped_by_type": dict(dropped_by_type),
        "drop_reasons": dict(drop_reasons),
    }
    return kept, stats


def format_example(example: EvalExample) -> str:
    """
    Plain-text rendering for review in a terminal.
    """
    lines = [f"{example.id}  [{example.type.value}, {example.difficulty}]"]
    for turn in example.history:
        lines.append(f"  ({turn.role}) {turn.content}")
    lines.append(f"Q: {example.question}")
    lines.append(f"A: {example.reference_answer}")
    for ev in example.evidence:
        lines.append(f"  - {ev.doc}, p. {ev.page}: \"{ev.text}\"")
    if not example.answerable:
        lines.append(f"  why unanswerable: {example.meta.get('why_unanswerable', '')}")
    return "\n".join(lines)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
