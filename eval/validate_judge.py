"""
Measure how far the LLM judge can be trusted, against human labels.

    python -m eval.validate_judge sample eval/results/<run>.json   # pick 20 judged answers
    python -m eval.validate_judge label                            # label them, blind to the judge
    python -m eval.validate_judge report                           # agreement + Cohen's kappa

Labels are saved after every answer to eval/judge_validation/labels.jsonl,
so labelling can stop and resume. `report` writes report.md and
report.json next to it.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import textwrap
from pathlib import Path

from app.evaluation.dataset import write_json
from app.evaluation.judge_validation import (
    LabelItem,
    agreement_report,
    items_from_records,
    sample_items,
)

OUT_DIR = Path("eval/judge_validation")


def read_items(path: Path) -> list[LabelItem]:
    with path.open(encoding="utf-8") as fh:
        return [LabelItem.model_validate_json(line) for line in fh if line.strip()]


def write_items(path: Path, items: list[LabelItem]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(i.model_dump_json() + "\n" for i in items), encoding="utf-8")
    tmp.replace(path)


def ask_yes_no(prompt: str) -> bool | None:
    while True:
        answer = input(f"{prompt} [y/n, x=save and exit] ").strip().lower()
        if answer in ("y", "n"):
            return answer == "y"
        if answer == "x":
            return None


def cmd_sample(args: argparse.Namespace) -> int:
    results = json.loads(args.results.read_text(encoding="utf-8"))
    generation = results.get("generation")
    if not generation:
        print("That results file has no generation section.", file=sys.stderr)
        return 2
    items = items_from_records(generation["examples"])
    picked = sample_items(items, args.n, random.Random(args.seed))
    if args.labels.exists() and not args.force:
        print(f"{args.labels} exists; pass --force to replace it.", file=sys.stderr)
        return 2
    write_items(args.labels, picked)
    (args.labels.parent / "source.json").write_text(
        json.dumps({"results": str(args.results), "run_id": results["run"]["run_id"], "seed": args.seed}, indent=2),
        encoding="utf-8",
    )
    print(f"Sampled {len(picked)} answers ({sum(i.judge_refusal for i in picked)} judged refusals) into {args.labels}")
    return 0


def cmd_label(args: argparse.Namespace) -> int:
    items = read_items(args.labels)
    todo = [i for i in items if not i.is_labelled]
    print(f"{len(todo)} of {len(items)} answers left to label.\n")

    for n, item in enumerate(todo, start=1):
        print("=" * 80)
        print(f"{n}/{len(todo)}  {item.id} ({item.type})")
        print(f"QUESTION: {item.question}\n")
        for p in item.passages:
            print(f"[{p['n']}] {p['doc']}, p. {p['page']}")
            print(textwrap.indent(textwrap.fill(p.get("text") or "", 100), "    "))
        print(f"\nANSWER:\n{textwrap.fill(item.answer, 100)}\n")

        refusal = ask_yes_no("Does the answer decline / say the documents don't cover the question?")
        if refusal is None:
            break
        item.human_refusal = refusal

        for claim in item.claims:
            cites = ", ".join(f"[{c}]" for c in claim.citations) or "no citation"
            supported = ask_yes_no(f"  Claim: \"{claim.text}\" ({cites})\n  Supported by the cited passages?")
            if supported is None:
                item.human_refusal = None  # leave this answer unlabelled
                break
            claim.human_supported = supported
        else:
            write_items(args.labels, items)
            continue
        break

    write_items(args.labels, items)
    done = sum(i.is_labelled for i in items)
    print(f"\n{done}/{len(items)} labelled. Run `python -m eval.validate_judge report` when done.")
    return 0


def render(report: dict) -> str:
    def f(v):
        return "–" if v is None else f"{v:.2f}"

    c, r = report["claims"], report["refusal"]
    conf = c["confusion"]
    return "\n".join([
        "# Judge validation",
        "",
        f"{report['n_labelled']} of {report['n_items']} sampled answers labelled by hand, blind to the judge.",
        "",
        "| Decision | n | Agreement | Cohen's κ |",
        "|---|---:|---:|---:|",
        f"| Claim supported by its citations | {c['n']} | {f(c['agreement'])} | {f(c['kappa'])} |",
        f"| Answer is a refusal | {r['n']} | {f(r['agreement'])} | {f(r['kappa'])} |",
        "",
        f"Mean absolute difference in per-answer faithfulness: {f(report['faithfulness_mean_abs_diff'])}",
        "",
        "Claim confusion (judge vs human):",
        "",
        "| | human: supported | human: unsupported |",
        "|---|---:|---:|",
        f"| judge: supported | {conf['both_supported']} | {conf['judge_only']} |",
        f"| judge: unsupported | {conf['human_only']} | {conf['both_unsupported']} |",
        "",
        "Humans label the judge's own claim split, so errors in how the judge splits answers into claims are not measured.",
        "",
    ])


def cmd_report(args: argparse.Namespace) -> int:
    report = agreement_report(read_items(args.labels))
    write_json(args.labels.parent / "report.json", report)
    markdown = render(report)
    (args.labels.parent / "report.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    parser.add_argument("--labels", type=Path, default=OUT_DIR / "labels.jsonl")
    sub = parser.add_subparsers(dest="command", required=True)

    sample = sub.add_parser("sample")
    sample.add_argument("results", type=Path)
    sample.add_argument("--n", type=int, default=20)
    sample.add_argument("--seed", type=int, default=7)
    sample.add_argument("--force", action="store_true")
    sample.set_defaults(func=cmd_sample)

    sub.add_parser("label").set_defaults(func=cmd_label)
    sub.add_parser("report").set_defaults(func=cmd_report)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
