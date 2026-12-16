"""
Builds a candidate evaluation set: sample → plan → generate → filter,
counting what every stage keeps and drops.
"""

from __future__ import annotations

import logging
import math
import random
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from app.evaluation.datagen import filters
from app.evaluation.datagen.generator import (
    TYPE_MIX,
    QuestionGenerator,
    passages_needed,
    plan_jobs,
    type_counts,
)
from app.evaluation.datagen.sampler import (
    PageText,
    allocate,
    is_eligible,
    page_lookup,
    sample_passages,
)
from app.llm.base import BaseLLM
from app.schemas.evaluation import EvalExample, QuestionType
from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)


@dataclass
class BuildResult:
    candidates: list[EvalExample]
    rejected: list[tuple[EvalExample, str]]
    funnel: dict[str, dict[str, int]]
    generation_failures: dict[str, str]
    llm_calls: dict[str, int] = field(default_factory=dict)
    prompt_versions: dict[str, str] = field(default_factory=dict)


class DatasetBuilder:
    def __init__(
        self,
        pages: Sequence[PageText],
        generator_llm: BaseLLM,
        judge_llm: BaseLLM,
        closed_book_llm: BaseLLM,
        embed: Callable[[str], Sequence[float]],
        retrieve: Callable[[str], Sequence[RetrievedChunk]],
        seed: int = 13,
    ) -> None:
        self._pages = list(pages)
        self._generator_llm = generator_llm
        self._judge_llm = judge_llm
        self._closed_book_llm = closed_book_llm
        self._embed = embed
        self._retrieve = retrieve
        self._seed = seed

    def _excerpts(self, rng: random.Random, per_doc: int = 4) -> dict[str, list[str]]:
        by_doc: dict[str, list[PageText]] = {}
        for page in self._pages:
            if is_eligible(page):
                by_doc.setdefault(page.doc, []).append(page)
        excerpts: dict[str, list[str]] = {}
        for doc, pages in by_doc.items():
            chosen = rng.sample(pages, min(per_doc, len(pages)))
            excerpts[doc] = [" ".join(p.text.split()[:60]) for p in chosen]
        return excerpts

    def build(
        self,
        target: int,
        oversample: float = 1.4,
        run_llm_filters: bool = True,
    ) -> BuildResult:
        rng = random.Random(self._seed)
        n_generate = math.ceil(target * oversample)
        counts = type_counts(n_generate, TYPE_MIX)

        eligible_by_doc = Counter(p.doc for p in self._pages if is_eligible(p))
        if not eligible_by_doc:
            raise ValueError(
                "No page is eligible as a question source (all too short, "
                "tables of contents or reference lists)."
            )

        passages = sample_passages(self._pages, passages_needed(counts), rng)
        unanswerable_docs = allocate(
            dict(eligible_by_doc), counts[QuestionType.UNANSWERABLE], min_share=0.15
        )

        jobs = plan_jobs(passages, counts, unanswerable_docs, rng)
        planned = Counter(job.type.value for job in jobs)

        generator = QuestionGenerator(self._generator_llm, self._excerpts(rng))
        outcome = generator.generate(jobs)
        generated = Counter(e.type.value for e in outcome.examples)
        logger.info(
            "Generated %d of %d planned questions in %d calls",
            len(outcome.examples), len(jobs), outcome.calls,
        )

        rejected: list[tuple[EvalExample, str]] = []
        survivors: list[EvalExample] = []
        lookup = page_lookup(self._pages)

        for example in outcome.examples:
            reason = filters.check_evidence(example, lookup) or filters.check_copying(example)
            if reason:
                rejected.append((example, reason))
            else:
                survivors.append(example)

        duplicates = filters.find_near_duplicates(survivors, self._embed)
        rejected += [(e, "near_duplicate") for e in survivors if e.id in duplicates]
        survivors = [e for e in survivors if e.id not in duplicates]

        llm_calls = {"generate": outcome.calls}

        if run_llm_filters:
            trivial_pool = [
                e for e in survivors
                if e.answerable and e.type != QuestionType.FOLLOW_UP
            ]
            trivial = filters.check_trivial(trivial_pool, self._closed_book_llm, self._judge_llm)
            llm_calls["triviality"] = trivial.calls

            unanswerable_pool = [e for e in survivors if not e.answerable]
            unanswerable = filters.check_unanswerable(unanswerable_pool, self._retrieve, self._judge_llm)
            llm_calls["unanswerable_check"] = unanswerable.calls

            dropped = {**trivial.rejected, **unanswerable.rejected}
            rejected += [(e, dropped[e.id]) for e in survivors if e.id in dropped]
            survivors = [e for e in survivors if e.id not in dropped]

        kept = Counter(e.type.value for e in survivors)
        reasons = Counter(reason for _, reason in rejected)
        failures = Counter(
            reason.split(":")[0] for reason in outcome.failed.values()
        )

        funnel = {
            "planned": dict(planned),
            "generated": dict(generated),
            "kept": dict(kept),
            "rejected_by_reason": dict(reasons),
            "generation_failures": dict(failures),
        }

        return BuildResult(
            candidates=survivors,
            rejected=rejected,
            funnel=funnel,
            generation_failures=outcome.failed,
            llm_calls=llm_calls,
            prompt_versions=generator.prompt_versions,
        )
