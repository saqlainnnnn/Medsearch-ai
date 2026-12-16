"""Combine the provisional ablation runs into one markdown table."""

import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
VARIANTS = {
    "P1_phase1_code": "Phase 1 code (baseline)",
    "A_plain_recursive": "A · plain text, fixed windows",
    "B_layout_recursive": "B · layout-aware, fixed windows",
    "C_section_noheaders": "C · section-aware, no headers",
    "D_section_headers": "D · section-aware + headers",
    "E_section_headers_tok2": "E · D + new BM25 tokenizer",
}
CONFIGS = ["bm25", "dense", "hybrid", "hybrid_rerank", "hybrid_rerank_parent"]


ROOT = HERE.parents[2]
INDEX_DIRS = {
    "P1_phase1_code": ROOT.parent / "Medsearch-ai-phase2" / "data" / "indexes-phase1",
    **{n: ROOT / "data" / "indexes-ablation" / n[0] for n in VARIANTS if n[0] in "ABCD"},
    "E_section_headers_tok2": ROOT / "data" / "indexes-ablation" / "D",  # same index, new tokenizer
}


def index_chunks(name):
    """Chunk count from the variant's index manifest (current version or legacy layout)."""
    base = INDEX_DIRS.get(name)
    if base is None or not base.exists():
        return ""
    current = base / "CURRENT"
    manifest = (base / "versions" / current.read_text().strip() / "manifest.json") if current.exists() else base / "manifest.json"
    return json.loads(manifest.read_text()).get("chunk_count", "") if manifest.exists() else ""


def load(name):
    files = sorted(glob.glob(str(HERE / name / "*.json")))
    return json.load(open(files[-1])) if files else None


COMPARISONS = [
    # (label, (variant, config) baseline, (variant, config) candidate)
    ("layout-aware loading (fixed windows)", ("A_plain_recursive", "hybrid_rerank"), ("B_layout_recursive", "hybrid_rerank")),
    ("section chunks vs fixed windows (hybrid)", ("B_layout_recursive", "hybrid"), ("C_section_noheaders", "hybrid")),
    ("contextual headers (hybrid)", ("C_section_noheaders", "hybrid"), ("D_section_headers", "hybrid")),
    ("contextual headers (dense)", ("C_section_noheaders", "dense"), ("D_section_headers", "dense")),
    ("reranking on section chunks", ("D_section_headers", "hybrid"), ("D_section_headers", "hybrid_rerank")),
    ("parent-child vs rerank", ("D_section_headers", "hybrid_rerank"), ("D_section_headers", "hybrid_rerank_parent")),
    ("Phase 1 production vs D hybrid", ("P1_phase1_code", "hybrid_rerank"), ("D_section_headers", "hybrid")),
    ("new BM25 tokenizer (bm25)", ("D_section_headers", "bm25"), ("E_section_headers_tok2", "bm25")),
    ("new BM25 tokenizer (hybrid)", ("D_section_headers", "hybrid"), ("E_section_headers_tok2", "hybrid")),
    ("new BM25 tokenizer (hybrid_rerank)", ("D_section_headers", "hybrid_rerank"), ("E_section_headers_tok2", "hybrid_rerank")),
]


def per_example(name, config, k="5", metric="recall_at_k"):
    d = load(name)
    if d is None:
        return None
    for r in d["retrieval"]:
        if r["name"] == config:
            return {e["id"]: e["metrics"][k][metric] for e in r["examples"]}
    return None


def paired_bootstrap(a: dict, b: dict, n: int = 10000, seed: int = 13):
    """Mean difference b - a over shared questions, with a 95% percentile CI."""
    import random

    ids = sorted(a.keys() & b.keys())
    diffs = [b[i] - a[i] for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return sum(diffs) / len(diffs), means[int(0.025 * n)], means[int(0.975 * n)], len(ids)


def main() -> None:
    rows = ["| Variant | Chunks | " + " | ".join(CONFIGS) + " |", "|---|---:|" + "---:|" * len(CONFIGS)]
    detail = ["| Variant | Config | R@5 | MRR@5 | nDCG@5 | R@10 | Tokens@5 | p50 ms |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, label in VARIANTS.items():
        d = load(name)
        if d is None:
            continue
        by = {r["name"]: r for r in d["retrieval"]}
        chunks = index_chunks(name)
        cells = []
        for c in CONFIGS:
            r = by.get(c)
            cells.append(f"{r['metrics']['overall']['@5']['recall_at_k']:.3f}" if r else "–")
            if r:
                o = r["metrics"]["overall"]
                detail.append(
                    f"| {label} | {c} | {o['@5']['recall_at_k']:.3f} | {o['@5']['mrr']:.3f} | {o['@5']['ndcg']:.3f} "
                    f"| {o['@10']['recall_at_k']:.3f} | {o.get('context_tokens@5') or float('nan'):.0f} | {r['latency_ms']['total']['p50']:.0f} |"
                )
        rows.append(f"| {label} | {chunks} | " + " | ".join(cells) + " |")
    print("Recall@5 (n = 124 answerable candidates)\n")
    print("\n".join(rows))
    print("\n\n" + "\n".join(detail))

    print("\n\nPaired bootstrap, recall@5 difference (candidate - baseline), 95% CI:\n")
    print("| Change | Baseline | Candidate | Δ R@5 | 95% CI |")
    print("|---|---|---|---:|---|")
    for label, (va, ca), (vb, cb) in COMPARISONS:
        a, b = per_example(va, ca), per_example(vb, cb)
        if a is None or b is None:
            continue
        mean, lo, hi, _ = paired_bootstrap(a, b)
        flag = "" if lo <= 0 <= hi else " **"
        print(f"| {label} | {va[:2].rstrip('_')} {ca} | {vb[:2].rstrip('_')} {cb} | {mean:+.3f}{flag} | [{lo:+.3f}, {hi:+.3f}] |")
    print("\n** = interval excludes 0.")


if __name__ == "__main__":
    sys.exit(main())
