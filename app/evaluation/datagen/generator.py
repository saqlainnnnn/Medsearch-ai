"""
Question generation: plan jobs from sampled passages, then generate
questions in batches (several passages per LLM call, to stay within
free-tier request quotas).
"""

from __future__ import annotations

import logging
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from app.evaluation.datagen.sampler import Passage
from app.evaluation.jsonutil import JSONExtractionError, extract_json_object
from app.evaluation.prompts import load_prompt
from app.llm.base import BaseLLM
from app.llm.cache import CachedLLM
from app.llm.exceptions import LLMError, LLMQuotaExceededError
from app.schemas.evaluation import EvalExample, Evidence, QuestionType, Turn

logger = logging.getLogger(__name__)

# Target share of each question type (sums to 1).
TYPE_MIX: dict[QuestionType, float] = {
    QuestionType.FACTUAL: 0.40,
    QuestionType.PARAPHRASED: 0.15,
    QuestionType.MULTI_HOP: 0.15,
    QuestionType.NUMERIC: 0.10,
    QuestionType.UNANSWERABLE: 0.15,
    QuestionType.FOLLOW_UP: 0.05,
}

KIND_INSTRUCTIONS: dict[QuestionType, str] = {
    QuestionType.FACTUAL: (
        "A direct factual question about one specific fact, recommendation or "
        "finding stated in the passage."
    ),
    QuestionType.PARAPHRASED: (
        "A question phrased the way a patient or a non-specialist would ask it, "
        "using DIFFERENT words from the passage: use synonyms or everyday "
        "language for the key terms (e.g. 'blood sugar' instead of 'glycemia', "
        "'kidney damage' instead of 'nephropathy') and do not reuse the "
        "passage's distinctive terms."
    ),
    QuestionType.NUMERIC: (
        "A question whose answer is a specific number, percentage, range or "
        "count stated in the passage (from a sentence or a table). The "
        "reference answer must contain that exact value."
    ),
}

BATCH_SIZE = 3  # keeps one call's output under a 1000 tokens/min provider cap


@dataclass
class Job:
    id: str
    type: QuestionType
    passages: list[Passage] = field(default_factory=list)
    doc: str | None = None  # for unanswerable jobs


def type_counts(total: int, mix: dict[QuestionType, float] = TYPE_MIX) -> dict[QuestionType, int]:
    """
    Integer counts per type summing to `total` (largest remainder).
    """
    exact = {t: total * share for t, share in mix.items()}
    counts = {t: math.floor(v) for t, v in exact.items()}
    leftover = total - sum(counts.values())
    for t in sorted(mix, key=lambda t: exact[t] - counts[t], reverse=True)[:leftover]:
        counts[t] += 1
    return counts


def passages_needed(counts: dict[QuestionType, int]) -> int:
    return sum(
        n * (2 if t == QuestionType.MULTI_HOP else 0 if t == QuestionType.UNANSWERABLE else 1)
        for t, n in counts.items()
    )


def plan_jobs(
    passages: Sequence[Passage],
    counts: dict[QuestionType, int],
    unanswerable_docs: dict[str, int],
    rng: random.Random,
) -> list[Job]:
    """
    Assign passages to question types.

    Numeric questions take the most number-dense passages. Multi-hop
    questions pair two passages from the same document on different
    pages. The rest are shuffled across factual, paraphrased and
    follow-up.
    """
    pool = list(passages)
    jobs: list[Job] = []

    n_numeric = counts.get(QuestionType.NUMERIC, 0)
    pool.sort(key=lambda p: p.numeric_density, reverse=True)
    numeric, pool = pool[:n_numeric], pool[n_numeric:]
    jobs += [Job(id="", type=QuestionType.NUMERIC, passages=[p]) for p in numeric]

    rng.shuffle(pool)

    n_multi = counts.get(QuestionType.MULTI_HOP, 0)
    used: set[str] = set()
    pairs: list[tuple[Passage, Passage]] = []
    for i, first in enumerate(pool):
        if len(pairs) >= n_multi:
            break
        if first.id in used:
            continue
        for second in pool[i + 1 :]:
            if second.id not in used and second.doc == first.doc and second.page != first.page:
                pairs.append((first, second))
                used |= {first.id, second.id}
                break
    if len(pairs) < n_multi:
        logger.warning("Only %d of %d multi-hop pairs could be formed.", len(pairs), n_multi)
    jobs += [Job(id="", type=QuestionType.MULTI_HOP, passages=[a, b]) for a, b in pairs]

    rest = [p for p in pool if p.id not in used]
    for qtype in (QuestionType.FACTUAL, QuestionType.PARAPHRASED, QuestionType.FOLLOW_UP):
        n = counts.get(qtype, 0)
        taken, rest = rest[:n], rest[n:]
        jobs += [Job(id="", type=qtype, passages=[p]) for p in taken]

    for doc, n in sorted(unanswerable_docs.items()):
        jobs += [Job(id="", type=QuestionType.UNANSWERABLE, doc=doc) for _ in range(n)]

    per_type: dict[QuestionType, int] = {}
    for job in jobs:
        per_type[job.type] = per_type.get(job.type, 0) + 1
        job.id = f"{job.type.value}-{per_type[job.type]:03d}"

    return jobs


def _batches(items: Sequence[Job], size: int) -> list[list[Job]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


@dataclass
class GenerationOutcome:
    examples: list[EvalExample] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)  # job id -> reason
    calls: int = 0


class QuestionGenerator:
    """
    Turns jobs into candidate EvalExamples with batched LLM calls.
    """

    def __init__(
        self,
        llm: BaseLLM,
        excerpts_by_doc: dict[str, list[str]],
        batch_size: int = BATCH_SIZE,
    ) -> None:
        self._llm = llm
        self._excerpts = excerpts_by_doc
        self._batch_size = batch_size
        self._prompts = {
            "single": load_prompt("gen_single_v1"),
            "multi_hop": load_prompt("gen_multi_hop_v1"),
            "follow_up": load_prompt("gen_follow_up_v1"),
            "unanswerable": load_prompt("gen_unanswerable_v1"),
        }

    @property
    def prompt_versions(self) -> dict[str, str]:
        return {p.name: p.sha256[:12] for p in self._prompts.values()}

    def _call(self, prompt: str, namespace: str) -> dict[str, Any]:
        llm = self._llm.with_namespace(namespace) if isinstance(self._llm, CachedLLM) else self._llm
        return extract_json_object(llm.complete(prompt).text)

    def generate(self, jobs: Sequence[Job]) -> GenerationOutcome:
        outcome = GenerationOutcome()

        by_type: dict[QuestionType, list[Job]] = {}
        for job in jobs:
            by_type.setdefault(job.type, []).append(job)

        for qtype, type_jobs in by_type.items():
            if qtype == QuestionType.UNANSWERABLE:
                by_doc: dict[str, list[Job]] = {}
                for job in type_jobs:
                    by_doc.setdefault(job.doc or "", []).append(job)
                groups = [b for doc_jobs in by_doc.values() for b in _batches(doc_jobs, self._batch_size)]
            else:
                groups = _batches(type_jobs, self._batch_size)

            for i, batch in enumerate(groups, start=1):
                logger.info("Generating %s: batch %d/%d", qtype.value, i, len(groups))
                outcome.calls += 1
                try:
                    self._run_batch(qtype, batch, outcome)
                except LLMQuotaExceededError:
                    raise
                except LLMError as exc:
                    for job in batch:
                        outcome.failed[job.id] = "llm_error"
                    logger.warning("Generation batch %s failed: %s", batch[0].id, exc)
                except (JSONExtractionError, KeyError, TypeError, ValueError) as exc:
                    for job in batch:
                        outcome.failed[job.id] = f"unparseable_batch: {type(exc).__name__}"
                    logger.warning("Generation batch %s failed: %s", batch[0].id, exc)

        return outcome

    def _run_batch(self, qtype: QuestionType, batch: list[Job], outcome: GenerationOutcome) -> None:
        namespace = f"gen:{batch[0].id}"

        if qtype == QuestionType.UNANSWERABLE:
            doc = batch[0].doc or ""
            prompt = self._prompts["unanswerable"].render(
                title=doc,
                excerpts="\n".join(f"- {e}" for e in self._excerpts.get(doc, [])),
                n=len(batch),
            )
            items = self._call(prompt, namespace).get("items", [])
            for job, item in zip(batch, items, strict=False):
                self._add(outcome, job, lambda item=item, job=job: EvalExample(
                    id=job.id,
                    question=str(item["question"]).strip(),
                    reference_answer="The documents do not contain this information.",
                    type=QuestionType.UNANSWERABLE,
                    answerable=False,
                    difficulty="medium",
                    meta={"doc": job.doc, "why_unanswerable": item.get("why_unanswerable")},
                ))
            for job in batch[len(items):]:
                outcome.failed[job.id] = "missing_from_batch"
            return

        if qtype == QuestionType.MULTI_HOP:
            labels = {f"Q{i}": job for i, job in enumerate(batch, start=1)}
            text = "\n\n".join(
                f"{label}:\nA (document: {job.passages[0].doc}): {job.passages[0].text}\n"
                f"B (document: {job.passages[1].doc}): {job.passages[1].text}"
                for label, job in labels.items()
            )
            prompt = self._prompts["multi_hop"].render(n=len(batch), passages=text)
            items = self._call(prompt, namespace).get("items", [])
            self._collect(outcome, labels, items, "pair_id", self._multi_hop_example)
            return

        labels = {f"P{i}": job for i, job in enumerate(batch, start=1)}
        text = "\n\n".join(
            f"{label} (document: {job.passages[0].doc}):\n{job.passages[0].text}"
            for label, job in labels.items()
        )

        if qtype == QuestionType.FOLLOW_UP:
            prompt = self._prompts["follow_up"].render(n=len(batch), passages=text)
            builder = self._follow_up_example
        else:
            prompt = self._prompts["single"].render(
                n=len(batch),
                passages=text,
                kind_instructions=KIND_INSTRUCTIONS[qtype],
            )
            builder = self._single_example

        items = self._call(prompt, namespace).get("items", [])
        self._collect(outcome, labels, items, "passage_id", builder)

    def _collect(self, outcome, labels, items, id_key, builder) -> None:
        seen: set[str] = set()
        for item in items:
            job = labels.get(str(item.get(id_key, "")).strip())
            if job is None or job.id in seen:
                continue
            seen.add(job.id)
            self._add(outcome, job, lambda item=item, job=job: builder(job, item))
        for job in labels.values():
            if job.id not in seen:
                outcome.failed[job.id] = "missing_from_batch"

    @staticmethod
    def _add(outcome: GenerationOutcome, job: Job, build) -> None:
        try:
            outcome.examples.append(build())
        except (KeyError, TypeError, ValueError, ValidationError) as exc:
            outcome.failed[job.id] = f"invalid_item: {type(exc).__name__}"

    @staticmethod
    def _meta(job: Job) -> dict[str, Any]:
        return {
            "job_id": job.id,
            "passages": [{"doc": p.doc, "page": p.page, "text": p.text} for p in job.passages],
        }

    @staticmethod
    def _difficulty(item: dict[str, Any]) -> str:
        value = str(item.get("difficulty", "medium")).lower()
        return value if value in {"easy", "medium", "hard"} else "medium"

    def _single_example(self, job: Job, item: dict[str, Any]) -> EvalExample:
        passage = job.passages[0]
        return EvalExample(
            id=job.id,
            question=str(item["question"]).strip(),
            reference_answer=str(item["reference_answer"]).strip(),
            evidence=[
                Evidence(doc=passage.doc, page=passage.page, text=str(q).strip())
                for q in item["evidence"]
            ],
            type=job.type,
            difficulty=self._difficulty(item),
            meta=self._meta(job),
        )

    def _multi_hop_example(self, job: Job, item: dict[str, Any]) -> EvalExample:
        by_label = {"A": job.passages[0], "B": job.passages[1]}
        evidence = []
        for entry in item["evidence"]:
            passage = by_label[str(entry["passage"]).strip().upper()]
            evidence.append(Evidence(doc=passage.doc, page=passage.page, text=str(entry["quote"]).strip()))
        return EvalExample(
            id=job.id,
            question=str(item["question"]).strip(),
            reference_answer=str(item["reference_answer"]).strip(),
            evidence=evidence,
            type=QuestionType.MULTI_HOP,
            difficulty=self._difficulty(item),
            meta=self._meta(job),
        )

    def _follow_up_example(self, job: Job, item: dict[str, Any]) -> EvalExample:
        passage = job.passages[0]
        return EvalExample(
            id=job.id,
            question=str(item["question"]).strip(),
            history=[
                Turn(role="user", content=str(item["first_question"]).strip()),
                Turn(role="assistant", content=str(item["first_answer"]).strip()),
            ],
            reference_answer=str(item["reference_answer"]).strip(),
            evidence=[
                Evidence(doc=passage.doc, page=passage.page, text=str(q).strip())
                for q in item["evidence"]
            ],
            type=QuestionType.FOLLOW_UP,
            difficulty=self._difficulty(item),
            meta=self._meta(job),
        )
