"""
Reading, writing and splitting evaluation datasets (JSONL).
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable, Sequence
from pathlib import Path

from app.schemas.evaluation import EvalExample


def read_examples(path: str | Path) -> list[EvalExample]:
    with Path(path).open(encoding="utf-8") as fh:
        return [EvalExample.model_validate_json(line) for line in fh if line.strip()]


def write_examples(path: str | Path, examples: Iterable[EvalExample]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for example in examples:
            fh.write(example.model_dump_json(exclude_none=False))
            fh.write("\n")


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stratified_split(
    examples: Sequence[EvalExample],
    holdout_fraction: float,
    seed: int,
) -> tuple[list[EvalExample], list[EvalExample]]:
    """
    Split into (dev, held-out), holding out `holdout_fraction` of each
    question type (rounded, at least 1 when a type has 2+ examples), so
    both splits keep the type mix. Deterministic for a given seed.
    """
    rng = random.Random(seed)
    by_type: dict[str, list[EvalExample]] = {}
    for example in sorted(examples, key=lambda e: e.id):
        by_type.setdefault(example.type.value, []).append(example)

    dev: list[EvalExample] = []
    held: list[EvalExample] = []
    for qtype in sorted(by_type):
        group = by_type[qtype]
        rng.shuffle(group)
        n_hold = round(len(group) * holdout_fraction)
        if n_hold == 0 and len(group) >= 2 and holdout_fraction > 0:
            n_hold = 1
        held += group[:n_hold]
        dev += group[n_hold:]

    return sorted(dev, key=lambda e: e.id), sorted(held, key=lambda e: e.id)


def write_json(path: str | Path, data: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
