"""
Evaluate retrieval (as an ablation) and answer generation on a dataset.

    python -m eval.run_eval                                  # full run on eval/datasets/v1.jsonl
    python -m eval.run_eval --retrieval-only                 # no LLM calls
    python -m eval.run_eval --fail-under hybrid_rerank.recall@5=0.7 \\
                            --fail-under generation.faithfulness=0.8

Retrieval configs (all on the same loaded index):
    bm25           BM25 only
    dense          FAISS only
    hybrid         BM25 + FAISS fused with RRF
    hybrid_rerank  hybrid, top-N candidates reranked by the cross-encoder
    hybrid_rerank_parent
                   hybrid_rerank with each hit replaced by its parent
                   passage (included when CHUNKER=section)

Generation runs once, on the production config (hybrid_rerank_parent if
PARENT_CHILD_RETRIEVAL is on, else hybrid_rerank), with the app's number
of contexts.

Writes eval/results/<run_id>.json (config, git SHA, dataset hash,
per-example records) and <run_id>.md. LLM calls are cached on disk,
so a rerun with unchanged inputs makes no API calls.

Exit codes: 0 ok, 1 a --fail-under threshold was missed, 2 bad
arguments, 3 an LLM quota ran out (rerun later to resume).
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config.settings import settings
from app.core.logging import setup_logging
from app.evaluation.dataset import file_sha256, read_examples, write_json
from app.evaluation.judge import JUDGE_PROMPT, AnswerJudge
from app.evaluation.prompts import load_prompt
from app.evaluation.llms import DEFAULT_CACHE_DIR, build_llm, judge_role, sut_role
from app.evaluation.report import render_markdown
from app.evaluation.runner import (
    DEFAULT_KS,
    check_thresholds,
    flatten_summary,
    parse_thresholds,
)
from app.evaluation.text import MATCH_THRESHOLD, NGRAM
from app.llm.exceptions import LLMQuotaExceededError
from app.observability.llm import ObservedLLM
from app.observability.tracing import build_tracer, set_tracer
from app.retrieval.sparse.tokenizer import TOKENIZER_VERSION

logger = logging.getLogger("eval.run_eval")

ALL_CONFIGS = ("bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_parent")
DEFAULT_CONFIGS = ("bm25", "dense", "hybrid", "hybrid_rerank")
PRODUCTION_CONFIG = "hybrid_rerank_parent" if settings.parent_child_retrieval else "hybrid_rerank"
DEFAULT_DATASET = Path("eval/datasets/v1.jsonl")
RESULTS_DIR = Path("eval/results")


def git_info() -> dict[str, Any]:
    def run(*cmd: str) -> str:
        try:
            return subprocess.run(
                ["git", *cmd], capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    status = run("status", "--porcelain", "--untracked-files=no")
    return {
        "sha": run("rev-parse", "HEAD") or "unknown",
        "branch": run("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
        "dirty": bool(status),
    }


def build_configs(names: list[str], max_k: int) -> dict[str, Any]:
    """
    Retrieval configs sharing one loaded index and embedder.
    """
    from app.bootstrap import build_retrieval_components, build_search_service
    from app.evaluation.runner import RetrievalConfig
    from app.retrieval.reranker.cross_encoder import CrossEncoderReranker
    from app.retrieval.reranker.identity import IdentityReranker
    from app.retrieval.single import DenseOnlyRetriever, SparseOnlyRetriever
    from app.services.search import SearchService

    components = build_retrieval_components(settings)
    components.indexing.load_or_build(Path(settings.raw_data_dir))
    pipeline = components.pipeline
    hybrid = pipeline.retriever

    identity = IdentityReranker()
    reranker = CrossEncoderReranker(settings.reranker_model) if any(n.startswith("hybrid_rerank") for n in names) else None
    if "hybrid_rerank_parent" in names and not len(components.parents):
        raise SystemExit("hybrid_rerank_parent needs an index with parent passages (CHUNKER=section).")
    builders = {
        "bm25": lambda: SearchService(
            pipeline.with_retriever(SparseOnlyRetriever(hybrid.sparse)),
            identity, candidate_k=max_k, final_k=max_k,
        ),
        "dense": lambda: SearchService(
            pipeline.with_retriever(DenseOnlyRetriever(hybrid.dense)),
            identity, candidate_k=max_k, final_k=max_k,
        ),
        "hybrid": lambda: SearchService(
            pipeline, identity, candidate_k=max_k, final_k=max_k
        ),
        "hybrid_rerank": lambda: build_search_service(
            settings, components, reranker,
            candidate_k=max(settings.top_k, max_k), final_k=max_k, parent_child=False,
        ),
        "hybrid_rerank_parent": lambda: build_search_service(
            settings, components, reranker,
            candidate_k=max(settings.top_k, max_k), final_k=max_k, parent_child=True,
        ),
    }
    descriptions = {
        "bm25": "BM25 only",
        "dense": f"{settings.embedding_model} + FAISS only",
        "hybrid": f"BM25 + dense, RRF (k={settings.rrf_k})",
        "hybrid_rerank": f"hybrid top {max(settings.top_k, max_k)} reranked by {settings.reranker_model}",
        "hybrid_rerank_parent": "hybrid_rerank, each hit replaced by its parent passage (deduplicated)",
    }

    return {
        name: RetrievalConfig(
            name=name,
            search=builders[name]().search,
            description=descriptions[name],
        )
        for name in names
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--configs", default=",".join(DEFAULT_CONFIGS + (("hybrid_rerank_parent",) if settings.chunker == "section" else ())), help="Comma-separated subset of: " + ", ".join(ALL_CONFIGS))
    parser.add_argument("--ks", default=",".join(map(str, DEFAULT_KS)))
    parser.add_argument("--retrieval-only", action="store_true", help="Skip generation and judging (no LLM calls).")
    parser.add_argument("--limit", type=int, help="Only the first N examples (smoke tests).")
    parser.add_argument("--judge-model", default=judge_role().model)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--note", default="", help="Free text stored with the run, e.g. 'provisional: unreviewed candidates'.")
    parser.add_argument("--fail-under", action="append", default=[], metavar="METRIC=VALUE", help="Exit 1 if METRIC is below VALUE (above, for false_refusal_rate). Repeatable.")
    args = parser.parse_args()

    try:
        thresholds = parse_thresholds(args.fail_under)
        ks = sorted({int(k) for k in args.ks.split(",")})
        config_names = [c.strip() for c in args.configs.split(",") if c.strip()]
        unknown = set(config_names) - set(ALL_CONFIGS)
        if unknown or not config_names or min(ks) < 1:
            raise ValueError(f"unknown configs {sorted(unknown)}" if unknown else "bad --configs/--ks")
    except ValueError as exc:
        parser.error(str(exc))
    if not args.dataset.is_file():
        parser.error(f"dataset not found: {args.dataset}")

    setup_logging(default_format="text")
    for noisy in ("httpx", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    examples = read_examples(args.dataset)
    if args.limit:
        examples = examples[: args.limit]

    run_started = datetime.now(UTC)
    git = git_info()
    run_id = f"{run_started:%Y%m%dT%H%M%SZ}-{git['sha'][:7]}"

    configs = build_configs(config_names, max(ks))

    # Every example becomes a trace tagged eval + run:<id> when Langfuse
    # keys are set (a no-op otherwise), so a run can be browsed and
    # compared in the tracer UI next to production traffic.
    tracer = build_tracer(settings)
    set_tracer(tracer)
    trace_tags = ["eval", f"run:{run_id}"]

    from app.evaluation.runner import evaluate_retrieval

    retrieval_results = []
    for name, config in configs.items():
        logger.info("Retrieval: %s (%s)", name, config.description)
        retrieval_results.append(evaluate_retrieval(examples, config, ks, trace_tags=trace_tags))

    sut = sut_role(settings)
    judge = judge_role(args.judge_model)

    prompt = load_prompt(JUDGE_PROMPT)

    results: dict[str, Any] = {
        "run": {
            "run_id": run_id,
            "started_at": run_started.isoformat(),
            "note": args.note,
            "git": git,
            "dataset": {
                "path": str(args.dataset),
                "sha256": file_sha256(args.dataset),
                "n_examples": len(examples),
                "limit": args.limit,
            },
            "config": {
                "embedding_model": settings.embedding_model,
                "reranker_model": settings.reranker_model,
                "chunk_size_tokens": settings.chunk_size_tokens,
                "chunk_overlap_tokens": settings.chunk_overlap_tokens,
                "rrf_k": settings.rrf_k,
                "bm25_tokenizer": TOKENIZER_VERSION,
                "candidate_k": settings.top_k,
                "final_k": settings.final_top_k,
                "ks": ks,
                "match_ngram": NGRAM,
                "match_threshold": MATCH_THRESHOLD,
            },
            "models": {"sut": sut.describe(), "judge": judge.describe()},
            "tracing": {"enabled": tracer.enabled, "tags": trace_tags},
            "judge_prompt": {"name": prompt.name, "sha256": prompt.sha256},
        },
        "retrieval": retrieval_results,
        "generation": None,
    }

    exit_code = 0

    if not args.retrieval_only:
        if PRODUCTION_CONFIG not in configs:
            parser.error(f"generation needs the {PRODUCTION_CONFIG} config (or pass --retrieval-only)")
        from app.evaluation.runner import GenerationEvaluator

        evaluator = GenerationEvaluator(
            search=configs[PRODUCTION_CONFIG].search,
            sut_llm=ObservedLLM(build_llm(settings, sut, args.cache_dir), name="sut"),
            judge=AnswerJudge(ObservedLLM(build_llm(settings, judge, args.cache_dir), name="judge"), prompt),
            final_k=settings.parent_top_k if settings.parent_child_retrieval else settings.final_top_k,
            trace_tags=trace_tags,
            config_name=PRODUCTION_CONFIG,
        )
        logger.info("Generation: %d questions with %s, judged by %s", len(examples), sut.model, judge.model)
        try:
            generation = evaluator.evaluate(
                examples,
                on_progress=lambda i, n: logger.info("  answered %d/%d", i, n) if i % 10 == 0 or i == n else None,
            )
        except LLMQuotaExceededError as exc:
            logger.error("%s. Finished calls are cached; rerun the same command later to resume.", exc)
            tracer.flush()
            return 3
        results["generation"] = {"config": PRODUCTION_CONFIG, **generation}

    tracer.flush()
    results["run"]["finished_at"] = datetime.now(UTC).isoformat()
    results["summary"] = flatten_summary(results)

    failures = check_thresholds(results["summary"], thresholds)
    results["thresholds"] = {"requested": thresholds, "failures": failures}

    json_path = args.out_dir / f"{run_id}.json"
    md_path = args.out_dir / f"{run_id}.md"
    write_json(json_path, results)
    markdown = render_markdown(results, headline_k=5 if 5 in ks else ks[-1])
    md_path.write_text(markdown, encoding="utf-8")

    print(markdown)
    logger.info("Wrote %s and %s", json_path, md_path)

    if failures:
        for failure in failures:
            logger.error("Threshold missed: %s", failure)
        exit_code = 1
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
