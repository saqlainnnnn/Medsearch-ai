"""
Checks the LLM judge against human labels.

A sample of judged answers is labelled by hand, blind to the judge's
verdicts: for every claim the judge extracted, "is it supported by the
passages the answer cites?", and for every answer, "is this a
refusal?". Agreement and Cohen's kappa between human and judge are
then reported per decision.

Limitation: humans label the judge's claim split, so errors in how the
judge splits an answer into claims are not measured, only its verdicts.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.evaluation.metrics import agreement


class LabelClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    citations: list[int] = Field(default_factory=list)
    judge_supported: bool
    human_supported: bool | None = None


class LabelItem(BaseModel):
    """
    One judged answer to be labelled by a person.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    type: str
    question: str
    answer: str
    passages: list[dict[str, Any]]
    claims: list[LabelClaim]
    judge_refusal: bool
    human_refusal: bool | None = None

    @property
    def is_labelled(self) -> bool:
        return self.human_refusal is not None and all(
            c.human_supported is not None for c in self.claims
        )


def items_from_records(records: Sequence[dict[str, Any]]) -> list[LabelItem]:
    """
    Label items from the generation records of a results file.
    """
    items = []
    for record in records:
        judgment = record.get("judgment")
        if not judgment or record.get("answer") is None:
            continue
        items.append(
            LabelItem(
                id=record["id"],
                type=record["type"],
                question=record.get("question", ""),
                answer=record["answer"],
                passages=[
                    {"n": i, **{k: c.get(k) for k in ("doc", "page", "text")}}
                    for i, c in enumerate(record.get("contexts", []), start=1)
                ],
                claims=[
                    LabelClaim(
                        text=c["text"],
                        citations=c.get("citations", []),
                        judge_supported=c["supported_by_citations"],
                    )
                    for c in judgment.get("claims", [])
                ],
                judge_refusal=judgment["is_refusal"],
            )
        )
    return items


def sample_items(
    items: Sequence[LabelItem],
    n: int,
    rng: random.Random,
    refusal_share: float = 0.25,
) -> list[LabelItem]:
    """
    Random sample of `n` items, with up to `refusal_share` of them
    judged refusals so refusal agreement gets enough examples, and the
    rest substantive answers (which carry the claims).
    """
    refusals = [i for i in items if i.judge_refusal]
    answers = [i for i in items if not i.judge_refusal]
    rng.shuffle(refusals)
    rng.shuffle(answers)

    n_ref = min(len(refusals), round(n * refusal_share))
    picked = refusals[:n_ref] + answers[: n - n_ref]
    if len(picked) < n:
        # Not enough answers: top up with remaining refusals.
        picked += refusals[n_ref : n_ref + n - len(picked)]
    return sorted(picked, key=lambda i: i.id)


def agreement_report(items: Sequence[LabelItem]) -> dict[str, Any]:
    """
    Judge-vs-human agreement over labelled items.
    """
    labelled = [i for i in items if i.is_labelled]

    judge_claims = [c.judge_supported for i in labelled for c in i.claims]
    human_claims = [bool(c.human_supported) for i in labelled for c in i.claims]
    claim_agree, claim_kappa = agreement(judge_claims, human_claims)

    judge_ref = [i.judge_refusal for i in labelled]
    human_ref = [bool(i.human_refusal) for i in labelled]
    ref_agree, ref_kappa = agreement(judge_ref, human_ref)

    def faithfulness(flags: list[bool]) -> float | None:
        return sum(flags) / len(flags) if flags else None

    diffs = []
    for item in labelled:
        j = faithfulness([c.judge_supported for c in item.claims])
        h = faithfulness([bool(c.human_supported) for c in item.claims])
        if j is not None and h is not None:
            diffs.append(abs(j - h))

    confusion = {
        "both_supported": sum(j and h for j, h in zip(judge_claims, human_claims, strict=True)),
        "judge_only": sum(j and not h for j, h in zip(judge_claims, human_claims, strict=True)),
        "human_only": sum(h and not j for j, h in zip(judge_claims, human_claims, strict=True)),
        "both_unsupported": sum(not j and not h for j, h in zip(judge_claims, human_claims, strict=True)),
    }

    return {
        "n_items": len(items),
        "n_labelled": len(labelled),
        "claims": {
            "n": len(judge_claims),
            "agreement": claim_agree,
            "kappa": claim_kappa,
            "confusion": confusion,
        },
        "refusal": {"n": len(judge_ref), "agreement": ref_agree, "kappa": ref_kappa},
        "faithfulness_mean_abs_diff": sum(diffs) / len(diffs) if diffs else None,
    }
