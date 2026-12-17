"""
Runs an evaluation dataset through retrieval configurations and the
answer generator, and aggregates the metrics.

Retrieval is evaluated for every configuration (the ablation).
Generation is evaluated once, on the production configuration, because
each answer costs one SUT call and one judge call.

The runner takes its components as arguments (search functions, LLMs,
judge), so tests drive it with fakes and the CLI in eval/run_eval.py
wires in the real ones.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from app.core.timing import record_stages
from app.observability.tracing import SpanHandle, get_tracer
from app.evaluation.judge import AnswerJudge, JudgeError
from app.evaluation.metrics import (
    citation_scores,
    mean_metrics,
    percentile,
    relevance_matrix,
    retrieval_metrics_at_k,
)
from app.llm.base import BaseLLM, LLMResponse
from app.llm.exceptions import LLMError, LLMQuotaExceededError
from app.schemas.evaluation import EvalExample, RetrievalMetrics
from app.schemas.retrieval import RetrievalResult, SearchQuery
from app.services.generation import GenerationService

logger = logging.getLogger(__name__)

DEFAULT_KS = (1, 3, 5, 10)
OVERALL = "overall"


SearchFn = Callable[[SearchQuery], RetrievalResult]


@dataclass(frozen=True)
class RetrievalConfig:
    """
    One retrieval setup in the ablation, e.g. "hybrid_rerank".
    `search` must return at least max(ks) chunks when available.
    """

    name: str
    search: SearchFn
    description: str = ""


# ---------------------------------------------------------------------
# LLM usage recording
# ---------------------------------------------------------------------


class RecordingLLM(BaseLLM):
    """
    Passes calls through and keeps every LLMResponse, so the runner can
    report token usage for a service that only returns text.
    """

    def __init__(self, inner: BaseLLM) -> None:
        self._inner = inner
        self.responses: list[LLMResponse] = []

    @property
    def model(self) -> str:
        return self._inner.model

    def complete(self, prompt: str) -> LLMResponse:
        response = self._inner.complete(prompt)
        self.responses.append(response)
        return response

    def pop(self) -> LLMResponse | None:
        return self.responses.pop() if self.responses else None


@dataclass
class TokenUsage:
    calls: int = 0
    cached_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def add(self, response: LLMResponse | None) -> None:
        if response is None:
            return
        self.calls += 1
        self.cached_calls += int(response.cached)
        self.prompt_tokens += response.prompt_tokens
        self.completion_tokens += response.completion_tokens

    def as_dict(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "cached_calls": self.cached_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }


# ---------------------------------------------------------------------
# Latency
# ---------------------------------------------------------------------


def summarize_latency(samples: dict[str, list[float]]) -> dict[str, dict[str, float | int | None]]:
    """
    p50/p95/mean per stage from per-query stage durations (ms).
    """
    return {
        stage: {
            "n": len(values),
            "p50": percentile(values, 50),
            "p95": percentile(values, 95),
            "mean": statistics.fmean(values) if values else None,
        }
        for stage, values in sorted(samples.items())
    }


def _merge_stages(into: dict[str, list[float]], stages: dict[str, list[float]], total_ms: float) -> None:
    for stage, values in stages.items():
        into[stage].append(sum(values))
    into["total"].append(total_ms)


# ---------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------


def retrieval_query(example: EvalExample) -> SearchQuery:
    """
    The query the system sees. The app has no conversation memory, so a
    follow-up is sent without its history, as a real user's would be.
    """
    return SearchQuery(query=example.question)


def _example_retrieval_record(
    example: EvalExample,
    result: RetrievalResult,
    ks: Sequence[int],
) -> dict[str, Any]:
    chunks = [rc.chunk for rc in result.retrieved_chunks[: max(ks)]]
    rel = relevance_matrix(chunks, example.evidence)
    metrics = {
        k: retrieval_metrics_at_k(rel, len(example.evidence), k).model_dump()
        for k in ks
    }
    first_hit = next((i + 1 for i, matched in enumerate(rel) if matched), None)
    token_counts = [c.token_count for c in chunks]
    return {
        "id": example.id,
        "type": example.type.value,
        "first_relevant_rank": first_hit,
        "retrieved": [
            {
                "doc": rc.chunk.source_title,
                "page": rc.chunk.page_number,
                "chunk_index": rc.chunk.chunk_index,
                "matches": sorted(rel[i]),
            }
            for i, rc in enumerate(result.retrieved_chunks[: max(ks)])
        ],
        "metrics": metrics,
        # What reaching k contexts costs in LLM input: parent passages buy
        # recall with tokens, and this makes that trade visible.
        "context_tokens": {k: sum(token_counts[:k]) for k in ks},
    }


def aggregate_retrieval(
    records: Sequence[dict[str, Any]],
    ks: Sequence[int],
) -> dict[str, dict[str, Any]]:
    """
    Mean metrics per k, overall and per question type.
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[OVERALL].append(record)
        groups[record["type"]].append(record)

    out: dict[str, dict[str, Any]] = {}
    for group, items in groups.items():
        out[group] = {"n": len(items)}
        for k in ks:
            mean = mean_metrics(
                RetrievalMetrics.model_validate(r["metrics"][k]) for r in items
            )
            out[group][f"@{k}"] = mean.model_dump() if mean else None
            out[group][f"context_tokens@{k}"] = (
                statistics.fmean(r["context_tokens"][k] for r in items) if items else None
            )
    return out


def _example_trace(
    kind: str,
    example: EvalExample,
    tags: Sequence[str],
    config_name: str,
):
    """
    One trace per eval example, tagged so a run (tag "run:<id>") and a
    configuration (tag "config:<name>") can be filtered in the tracer UI.
    """
    return get_tracer().trace(
        f"eval.{kind}",
        input={"question": example.question},
        tags=[*tags, kind, f"config:{config_name}"],
        metadata={"example_id": example.id, "type": example.type.value, "config": config_name},
    )


def _score_all(span: SpanHandle, scores: dict[str, float | None]) -> None:
    for name, value in scores.items():
        if value is not None:
            span.score(name, float(value))


def evaluate_retrieval(
    examples: Sequence[EvalExample],
    config: RetrievalConfig,
    ks: Sequence[int] = DEFAULT_KS,
    *,
    trace_tags: Sequence[str] = (),
) -> dict[str, Any]:
    """
    Retrieval metrics and stage latency for one configuration.
    Examples without evidence (unanswerable) are skipped.

    Each example is traced (see `_example_trace`) with its metrics at
    the largest k as scores.
    """
    records: list[dict[str, Any]] = []
    latency: dict[str, list[float]] = defaultdict(list)
    score_k = max(ks)

    for example in examples:
        if not example.evidence:
            continue
        with _example_trace("retrieval", example, trace_tags, config.name) as root:
            started = time.perf_counter()
            with record_stages() as stages:
                result = config.search(retrieval_query(example))
            _merge_stages(latency, stages, (time.perf_counter() - started) * 1000)
            record = _example_retrieval_record(example, result, ks)
            root.update(output={"retrieved": record["retrieved"], "first_relevant_rank": record["first_relevant_rank"]})
            _score_all(
                root,
                {
                    f"{name.removesuffix('_at_k')}@{score_k}": value
                    for name, value in record["metrics"][score_k].items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                },
            )
        records.append(record)

    return {
        "name": config.name,
        "description": config.description,
        "metrics": aggregate_retrieval(records, ks),
        "latency_ms": summarize_latency(latency),
        "examples": records,
    }


# ---------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------


@dataclass
class GenerationRecord:
    id: str
    type: str
    answerable: bool
    question: str = ""
    answer: str | None = None
    error: str | None = None
    cited: list[int] = field(default_factory=list)
    citation_precision: float | None = None
    citation_recall: float | None = None
    judgment: dict[str, Any] | None = None
    faithfulness: float | None = None
    groundedness: float | None = None
    relevance: float | None = None
    correctness: float | None = None
    is_refusal: bool | None = None
    contexts: list[dict[str, Any]] = field(default_factory=list)


def _mean(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.fmean(present) if present else None


def aggregate_generation(records: Sequence[GenerationRecord]) -> dict[str, Any]:
    """
    Generation metrics overall and per type.

    - faithfulness: claims supported by their own citations (judge).
    - groundedness: claims supported by any retrieved passage (judge).
    - answer_relevance: judge 1-5 rescaled to 0-1.
    - correctness: judge 1-5 vs reference, rescaled; answerable only.
    - citation_precision / citation_recall: cited chunks vs labelled
      evidence (deterministic, answerable only).
    - refusal_accuracy: unanswerable questions the system declined.
    - false_refusal_rate: answerable questions the system declined.
    """

    def summarize(items: Sequence[GenerationRecord]) -> dict[str, Any]:
        judged = [r for r in items if r.judgment is not None]
        answerable = [r for r in judged if r.answerable]
        unanswerable = [r for r in judged if not r.answerable]
        substantive = [r for r in answerable if not r.is_refusal]
        return {
            "n": len(items),
            "n_judged": len(judged),
            "n_errors": sum(1 for r in items if r.error),
            "faithfulness": _mean([r.faithfulness for r in substantive]),
            "groundedness": _mean([r.groundedness for r in substantive]),
            "answer_relevance": _mean([r.relevance for r in answerable]),
            "correctness": _mean([r.correctness for r in answerable]),
            "citation_precision": _mean([r.citation_precision for r in substantive]),
            "citation_recall": _mean([r.citation_recall for r in substantive]),
            "refusal_accuracy": _mean([float(bool(r.is_refusal)) for r in unanswerable]),
            "false_refusal_rate": _mean([float(bool(r.is_refusal)) for r in answerable]),
        }

    groups: dict[str, list[GenerationRecord]] = defaultdict(list)
    for record in records:
        groups[OVERALL].append(record)
        groups[record.type].append(record)
    return {group: summarize(items) for group, items in groups.items()}


class GenerationEvaluator:
    """
    Answers each question with the production pipeline and judges it.
    """

    def __init__(
        self,
        search: SearchFn,
        sut_llm: BaseLLM,
        judge: AnswerJudge,
        final_k: int,
        *,
        trace_tags: Sequence[str] = (),
        config_name: str = "production",
    ) -> None:
        self._trace_tags = tuple(trace_tags)
        self._config_name = config_name
        self._search = search
        self._sut = RecordingLLM(sut_llm)
        self._generation = GenerationService(self._sut)
        self._judge = judge
        self._final_k = final_k
        self.sut_usage = TokenUsage()
        self.judge_usage = TokenUsage()

    def evaluate_one(
        self,
        example: EvalExample,
        latency: dict[str, list[float]],
    ) -> GenerationRecord:
        """
        Answer and judge one example inside its own trace; the judge's
        scores and citation precision/recall become trace scores.
        """
        with _example_trace("generation", example, self._trace_tags, self._config_name) as root:
            record = self._evaluate_one(example, latency)
            root.update(
                output={"answer": record.answer, "cited": record.cited, "error": record.error},
            )
            _score_all(
                root,
                {
                    "faithfulness": record.faithfulness,
                    "groundedness": record.groundedness,
                    "relevance": record.relevance,
                    "correctness": record.correctness,
                    "citation_precision": record.citation_precision,
                    "citation_recall": record.citation_recall,
                    "is_refusal": None if record.is_refusal is None else float(record.is_refusal),
                },
            )
        return record

    def _evaluate_one(
        self,
        example: EvalExample,
        latency: dict[str, list[float]],
    ) -> GenerationRecord:
        record = GenerationRecord(
            id=example.id,
            type=example.type.value,
            answerable=example.answerable,
            question=example.question,
        )

        started = time.perf_counter()
        with record_stages() as stages:
            result = self._search(retrieval_query(example))
            result = result.model_copy(
                update={"retrieved_chunks": result.retrieved_chunks[: self._final_k]}
            )
            contexts = result.retrieved_chunks
            record.contexts = [
                {
                    "doc": c.chunk.source_title,
                    "page": c.chunk.page_number,
                    "chunk_index": c.chunk.chunk_index,
                    "text": c.chunk.content,  # kept for judge validation
                }
                for c in contexts
            ]
            try:
                answer = self._generation.generate(result)
            except LLMQuotaExceededError:
                raise
            except LLMError as exc:
                self.sut_usage.add(self._sut.pop())
                record.error = f"generation: {exc}"
                return record

        sut_response = self._sut.pop()
        self.sut_usage.add(sut_response)
        _merge_stages(latency, stages, (time.perf_counter() - started) * 1000)
        if sut_response is not None:
            latency["llm_tokens_out"].append(float(sut_response.completion_tokens))

        record.answer = answer.answer
        record.cited = [c.context_index for c in answer.citations if c.context_index]
        cited_chunks = [contexts[i - 1].chunk for i in record.cited]
        record.citation_precision, record.citation_recall = citation_scores(
            cited_chunks, example.evidence
        )

        try:
            judgment, judge_response = self._judge.judge(
                question=example.question,
                answer=answer.answer,
                contexts=contexts,
                reference_answer=example.reference_answer if example.answerable else None,
            )
        except LLMQuotaExceededError:
            raise
        except (JudgeError, LLMError) as exc:
            record.error = f"judge: {exc}"
            return record

        self.judge_usage.add(judge_response)
        record.judgment = judgment.model_dump()
        record.faithfulness = judgment.faithfulness
        record.groundedness = judgment.groundedness
        record.relevance = judgment.relevance_score
        record.correctness = judgment.correctness_score
        record.is_refusal = judgment.is_refusal
        return record

    def evaluate(
        self,
        examples: Sequence[EvalExample],
        on_progress: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        latency: dict[str, list[float]] = defaultdict(list)
        records: list[GenerationRecord] = []

        for i, example in enumerate(examples, start=1):
            records.append(self.evaluate_one(example, latency))
            if on_progress:
                on_progress(i, len(examples))

        tokens_out = latency.pop("llm_tokens_out", [])
        return {
            "metrics": aggregate_generation(records),
            "latency_ms": summarize_latency(latency),
            "completion_tokens": {
                "p50": percentile(tokens_out, 50),
                "p95": percentile(tokens_out, 95),
            },
            "usage": {
                "sut": self.sut_usage.as_dict(),
                "judge": self.judge_usage.as_dict(),
            },
            "examples": [r.__dict__ for r in records],
        }


# ---------------------------------------------------------------------
# Summaries and thresholds
# ---------------------------------------------------------------------


def flatten_summary(results: dict[str, Any]) -> dict[str, float]:
    """
    Flat metric names for --fail-under and dashboards:
    "<config>.<metric>@<k>" for retrieval (overall), "generation.<metric>".
    """
    flat: dict[str, float] = {}
    for config in results.get("retrieval", []):
        overall = config["metrics"].get(OVERALL, {})
        for key, metrics in overall.items():
            if not key.startswith("@") or metrics is None:
                continue
            k = key[1:]
            for metric, value in metrics.items():
                short = metric.removesuffix("_at_k")
                flat[f"{config['name']}.{short}@{k}"] = value
    generation = results.get("generation")
    if generation:
        for metric, value in generation["metrics"].get(OVERALL, {}).items():
            if isinstance(value, float):
                flat[f"generation.{metric}"] = value
    return flat


def parse_thresholds(specs: Sequence[str]) -> dict[str, float]:
    """
    Parse "name=value" pairs. Raises ValueError on bad input.
    """
    out: dict[str, float] = {}
    for spec in specs:
        name, sep, value = spec.partition("=")
        if not sep or not name.strip():
            raise ValueError(f"Expected metric=value, got {spec!r}")
        out[name.strip()] = float(value)
    return out


# Metrics where lower is better; --fail-under fails when they go above.
LOWER_IS_BETTER = frozenset({"generation.false_refusal_rate"})


def check_thresholds(
    summary: dict[str, float],
    thresholds: dict[str, float],
) -> list[str]:
    """
    Human-readable failures; empty when every threshold is met.
    A threshold on a metric the run did not produce is a failure, so a
    typo can't silently pass CI.
    """
    failures = []
    for name, limit in thresholds.items():
        if name not in summary:
            failures.append(f"{name}: not produced by this run")
            continue
        value = summary[name]
        if name in LOWER_IS_BETTER:
            if value > limit:
                failures.append(f"{name} = {value:.3f} > {limit:.3f}")
        elif value < limit:
            failures.append(f"{name} = {value:.3f} < {limit:.3f}")
    return failures
