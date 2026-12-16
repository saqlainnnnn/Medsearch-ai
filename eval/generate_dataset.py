"""
Generate candidate evaluation questions from the PDFs in data/raw.

    python -m eval.generate_dataset --target 150

Writes to eval/datasets/:
    candidates.jsonl          questions that passed every automatic filter
    rejected.jsonl            dropped questions, each with its reason
    generation_manifest.json  funnel counts, models, prompt hashes, seed
    candidates_report.md      human-readable review sheet

Every LLM call is cached under eval/.cache/llm, so if the run stops
(e.g. on a daily quota), rerunning the same command resumes without
repeating finished calls.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from app.config.settings import settings
from app.core.logging import setup_logging
from app.evaluation.dataset import write_examples, write_json
from app.evaluation.llms import DEFAULT_CACHE_DIR, LLMRole, build_llm, generator_role, judge_role, sut_role
from app.llm.exceptions import LLMQuotaExceededError
from app.schemas.evaluation import EvalExample

logger = logging.getLogger("eval.generate_dataset")

OUT_DIR = Path("eval/datasets")


def render_report(candidates: list[EvalExample], manifest: dict) -> str:
    funnel = manifest["funnel"]
    types = sorted(set(funnel["planned"]) | set(funnel["kept"]))

    lines = [
        "# Candidate evaluation questions",
        "",
        f"Generated {manifest['created_at']} with `{manifest['models']['generator']['model']}` "
        f"(judge `{manifest['models']['judge']['model']}`), seed {manifest['seed']}.",
        "",
        "## Funnel",
        "",
        "| Type | Planned | Generated | Kept |",
        "|---|---:|---:|---:|",
    ]
    for t in types:
        lines.append(
            f"| {t} | {funnel['planned'].get(t, 0)} | {funnel['generated'].get(t, 0)} | {funnel['kept'].get(t, 0)} |"
        )
    lines.append(
        f"| **total** | {sum(funnel['planned'].values())} | {sum(funnel['generated'].values())} | "
        f"{sum(funnel['kept'].values())} |"
    )
    lines += ["", "Rejected by reason:", ""]
    for reason, n in sorted(funnel["rejected_by_reason"].items(), key=lambda kv: -kv[1]):
        lines.append(f"- `{reason}`: {n}")
    for reason, n in funnel["generation_failures"].items():
        lines.append(f"- generation failure `{reason}`: {n}")

    lines += ["", "## Questions", ""]
    for ex in candidates:
        lines.append(f"### {ex.id} · {ex.type.value} · {ex.difficulty}")
        lines.append("")
        for turn in ex.history:
            lines.append(f"> _{turn.role}:_ {turn.content}")
        if ex.history:
            lines.append("")
        lines.append(f"**Q:** {ex.question}")
        lines.append("")
        lines.append(f"**A:** {ex.reference_answer}")
        lines.append("")
        for ev in ex.evidence:
            lines.append(f"- _{ev.doc}, p. {ev.page}:_ “{ev.text}”")
        if not ex.answerable:
            lines.append(f"- _why unanswerable:_ {ex.meta.get('why_unanswerable', '')}")
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--target", type=int, default=150, help="Candidates wanted after filtering.")
    parser.add_argument("--oversample", type=float, default=1.4, help="Generate target × this, to absorb filter losses.")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--source-dir", type=Path, default=Path(settings.raw_data_dir))
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--generator-model", default=generator_role().model)
    parser.add_argument("--judge-model", default=judge_role().model)
    parser.add_argument("--skip-llm-filters", action="store_true", help="Skip the triviality and unanswerable checks.")
    args = parser.parse_args()

    setup_logging(default_format="text")
    for noisy in ("httpx", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    # Heavy imports after argparse so --help is instant.
    from app.bootstrap import build_retrieval_components
    from app.evaluation.datagen.builder import DatasetBuilder
    from app.evaluation.datagen.sampler import load_pages
    from app.ingestion.cleaner import MedicalTextCleaner
    from app.ingestion.loader import PDFDocumentLoader
    from app.retrieval.reranker.cross_encoder import CrossEncoderReranker
    from app.schemas.retrieval import SearchQuery
    from app.services.search import SearchService

    pdfs = sorted(args.source_dir.glob("*.pdf"))
    pages = load_pages(pdfs, PDFDocumentLoader(), MedicalTextCleaner())
    logger.info("Loaded %d pages from %d PDFs", len(pages), len(pdfs))

    components = build_retrieval_components(settings)
    components.indexing.load_or_build(args.source_dir)
    search = SearchService(
        components.pipeline,
        CrossEncoderReranker(settings.reranker_model),
        final_k=3,
    )

    gen_role = generator_role(args.generator_model)
    jdg_role = judge_role(args.judge_model)
    generator_llm = build_llm(settings, gen_role, args.cache_dir)
    judge_llm = build_llm(settings, jdg_role, args.cache_dir)
    # Closed-book answers come from the app's own model: a question that
    # model answers without retrieval doesn't test retrieval.
    sut = sut_role(settings)
    cb_role = LLMRole(name="closed_book", model=sut.model, temperature=0.0, max_tokens=2048,
                      extra_params={"response_format": {"type": "json_object"}})
    closed_book_llm = build_llm(settings, cb_role, args.cache_dir)

    builder = DatasetBuilder(
        pages=pages,
        generator_llm=generator_llm,
        judge_llm=judge_llm,
        closed_book_llm=closed_book_llm,
        embed=components.embedder.embed_query,
        retrieve=lambda q: search.search(SearchQuery(query=q)).retrieved_chunks,
        seed=args.seed,
    )

    try:
        result = builder.build(args.target, args.oversample, run_llm_filters=not args.skip_llm_filters)
    except LLMQuotaExceededError as exc:
        logger.error(
            "%s. Finished calls are cached; rerun the same command later to resume.", exc
        )
        return 3

    out = args.out_dir
    write_examples(out / "candidates.jsonl", result.candidates)
    with (out / "rejected.jsonl").open("w", encoding="utf-8") as fh:
        for example, reason in result.rejected:
            fh.write(json.dumps({"reason": reason, "example": example.model_dump(mode="json")}))
            fh.write("\n")

    manifest = {
        "created_at": datetime.now(UTC).isoformat(),
        "seed": args.seed,
        "target": args.target,
        "oversample": args.oversample,
        "sources": [p.name for p in pdfs],
        "models": {"generator": gen_role.describe(), "judge": jdg_role.describe(), "closed_book": cb_role.describe()},
        "prompt_versions": result.prompt_versions,
        "llm_calls": result.llm_calls,
        "llm_cache": {"generator_hits": generator_llm.hits, "judge_hits": judge_llm.hits},
        "funnel": result.funnel,
        "llm_filters": not args.skip_llm_filters,
    }
    write_json(out / "generation_manifest.json", manifest)
    (out / "candidates_report.md").write_text(render_report(result.candidates, manifest), encoding="utf-8")

    kept = Counter(e.type.value for e in result.candidates)
    logger.info("Kept %d candidates: %s", len(result.candidates), dict(kept))
    logger.info("Rejected: %s", result.funnel["rejected_by_reason"])
    logger.info("Wrote %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
