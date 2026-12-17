"""
Markdown rendering of evaluation results.
"""

from __future__ import annotations

from typing import Any

from app.evaluation.runner import OVERALL


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _ms(value: float | None) -> str:
    return "–" if value is None else f"{value:.0f}"


def retrieval_table(results: dict[str, Any], k: int) -> list[str]:
    lines = [
        f"| Config | n | Recall@{k} | Precision@{k} | MRR@{k} | nDCG@{k} | Hit@{k} | Tokens@{k} | p50 ms | p95 ms |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for config in results["retrieval"]:
        overall = config["metrics"].get(OVERALL)
        if not overall:
            continue
        m = overall.get(f"@{k}") or {}
        total = config["latency_ms"].get("total", {})
        lines.append(
            f"| {config['name']} | {overall['n']} | {_fmt(m.get('recall_at_k'))} | "
            f"{_fmt(m.get('precision_at_k'))} | {_fmt(m.get('mrr'))} | {_fmt(m.get('ndcg'))} | "
            f"{_fmt(m.get('hit_rate'))} | {_ms(overall.get(f'context_tokens@{k}'))} | "
            f"{_ms(total.get('p50'))} | {_ms(total.get('p95'))} |"
        )
    return lines


def per_type_table(results: dict[str, Any], k: int) -> list[str]:
    configs = results["retrieval"]
    types = sorted(
        {t for c in configs for t in c["metrics"] if t != OVERALL}
    )
    header = "| Type | n | " + " | ".join(c["name"] for c in configs) + " |"
    lines = [
        f"Recall@{k} by question type:",
        "",
        header,
        "|---|---:|" + "---:|" * len(configs),
    ]
    for t in types:
        n = next((c["metrics"][t]["n"] for c in configs if t in c["metrics"]), 0)
        cells = []
        for c in configs:
            m = (c["metrics"].get(t) or {}).get(f"@{k}") or {}
            cells.append(_fmt(m.get("recall_at_k")))
        lines.append(f"| {t} | {n} | " + " | ".join(cells) + " |")
    return lines


GENERATION_COLUMNS = [
    ("faithfulness", "Faithfulness"),
    ("groundedness", "Groundedness"),
    ("answer_relevance", "Relevance"),
    ("correctness", "Correctness"),
    ("citation_precision", "Cite P"),
    ("citation_recall", "Cite R"),
    ("refusal_accuracy", "Refusal acc."),
    ("false_refusal_rate", "False refusal"),
]


def generation_table(generation: dict[str, Any]) -> list[str]:
    metrics = generation["metrics"]
    lines = [
        "| Type | n | " + " | ".join(label for _, label in GENERATION_COLUMNS) + " |",
        "|---|---:|" + "---:|" * len(GENERATION_COLUMNS),
    ]
    order = [OVERALL] + sorted(t for t in metrics if t != OVERALL)
    for group in order:
        row = metrics[group]
        name = f"**{group}**" if group == OVERALL else group
        lines.append(
            f"| {name} | {row['n']} | "
            + " | ".join(_fmt(row.get(key)) for key, _ in GENERATION_COLUMNS)
            + " |"
        )
    return lines


def latency_table(stages: dict[str, dict[str, Any]]) -> list[str]:
    lines = ["| Stage | n | p50 ms | p95 ms |", "|---|---:|---:|---:|"]
    for stage, s in stages.items():
        lines.append(f"| {stage} | {s['n']} | {_ms(s['p50'])} | {_ms(s['p95'])} |")
    return lines


def render_markdown(results: dict[str, Any], headline_k: int = 5) -> str:
    meta = results["run"]
    lines = [
        f"# Evaluation run {meta['run_id']}",
        "",
        f"- Dataset: `{meta['dataset']['path']}` ({meta['dataset']['n_examples']} examples, "
        f"sha256 `{meta['dataset']['sha256'][:12]}`)",
        f"- Code: `{meta['git']['sha'][:10]}`{' (dirty)' if meta['git']['dirty'] else ''}",
        f"- Embedder `{meta['config']['embedding_model']}`, reranker `{meta['config']['reranker_model']}`, "
        f"candidates {meta['config']['candidate_k']}, final k {meta['config']['final_k']}",
        f"- Evidence match: {meta['config']['match_ngram']}-gram coverage ≥ {meta['config']['match_threshold']}",
    ]
    if meta.get("note"):
        lines.append(f"- Note: {meta['note']}")

    lines += ["", f"## Retrieval (k = {headline_k})", ""]
    lines += retrieval_table(results, headline_k)
    lines += [""]
    lines += per_type_table(results, headline_k)
    lines += [
        "",
        "Unanswerable questions have no evidence and are excluded from retrieval metrics. "
        "Follow-ups are sent without their history (the app has no conversation memory).",
    ]

    generation = results.get("generation")
    if generation:
        models = meta["models"]
        lines += [
            "",
            "## Generation",
            "",
            f"System `{models['sut']['model']}` on config `{generation['config']}`, "
            f"judged by `{models['judge']['model']}` (prompt `{meta['judge_prompt']['name']}` "
            f"`{meta['judge_prompt']['sha256'][:12]}`).",
            "",
        ]
        lines += generation_table(generation)
        lines += ["", "### Latency (end to end)", ""]
        lines += latency_table(generation["latency_ms"])
        usage = generation["usage"]
        lines += [
            "",
            "### Token usage",
            "",
            "| Role | Calls | Cached | Prompt tokens | Completion tokens |",
            "|---|---:|---:|---:|---:|",
        ]
        for role in ("sut", "judge"):
            u = usage[role]
            lines.append(
                f"| {role} | {u['calls']} | {u['cached_calls']} | {u['prompt_tokens']} | {u['completion_tokens']} |"
            )

    return "\n".join(lines) + "\n"
