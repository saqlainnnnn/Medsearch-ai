"""
Review generated candidates and freeze the evaluation dataset.

    python -m eval.review status
    python -m eval.review review                     # interactive, resumable
    python -m eval.review decide factual-003 numeric-001 --drop --reason "trivial"
    python -m eval.review decide factual-004 --keep --set question="..."
    python -m eval.review finalize                   # writes v1.jsonl + v1_heldout.jsonl

Decisions are saved to eval/datasets/review_decisions.json after every
change. `finalize` keeps the accepted candidates (with edits), holds
out a stratified 20% as a frozen test split, and writes a manifest
with the full funnel: planned → generated → passed filters → kept by
a human.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from app.evaluation.dataset import (
    file_sha256,
    read_examples,
    stratified_split,
    write_examples,
    write_json,
)
from app.evaluation.review import ReviewLog, apply_decisions, format_example, load_json

DATASET_DIR = Path("eval/datasets")

HELP = """[k]eep  [d]rop  [q]uestion edit  [a]nswer edit  [h]ardness  [s]kip  [x] save and exit"""


def cmd_status(args: argparse.Namespace) -> int:
    candidates = read_examples(args.candidates)
    log = ReviewLog.load(args.decisions)
    _, stats = apply_decisions(candidates, log)
    print(f"{stats['decided']}/{stats['candidates']} reviewed: "
          f"{stats['kept']} kept ({stats['edited']} edited), {stats['dropped']} dropped")
    pending = Counter(c.type.value for c in log.pending(candidates))
    print("kept by type:   ", dict(sorted(stats["kept_by_type"].items())))
    print("pending by type:", dict(sorted(pending.items())))
    if stats["drop_reasons"]:
        print("drop reasons:   ", stats["drop_reasons"])
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    candidates = read_examples(args.candidates)
    log = ReviewLog.load(args.decisions)
    pending = log.pending(candidates)
    print(f"{len(pending)} candidates to review. {HELP}\n")

    for n, example in enumerate(pending, start=1):
        edits: dict[str, str] = {}
        while True:
            print(f"--- {n}/{len(pending)} ---")
            print(format_example(example.model_copy(update=edits)))
            choice = input(f"{HELP}\n> ").strip().lower()
            if choice == "k":
                log.decide(example.id, "keep", edits=edits)
                break
            if choice == "d":
                reason = input("reason (e.g. trivial, ambiguous, wrong answer, bad evidence): ").strip()
                log.decide(example.id, "drop", reason=reason)
                break
            if choice == "q":
                edits["question"] = input("new question: ").strip() or example.question
            elif choice == "a":
                edits["reference_answer"] = input("new answer: ").strip() or example.reference_answer
            elif choice == "h":
                level = input("difficulty (easy/medium/hard): ").strip()
                if level in ("easy", "medium", "hard"):
                    edits["difficulty"] = level
            elif choice == "s":
                break
            elif choice == "x":
                log.save(args.decisions)
                return 0
        log.save(args.decisions)

    print("All candidates reviewed. Run `python -m eval.review finalize`.")
    return 0


def cmd_decide(args: argparse.Namespace) -> int:
    candidates = {c.id for c in read_examples(args.candidates)}
    unknown = [i for i in args.ids if i not in candidates]
    if unknown:
        print(f"Unknown ids: {unknown}", file=sys.stderr)
        return 2
    edits = dict(kv.split("=", 1) for kv in args.set)
    log = ReviewLog.load(args.decisions)
    for example_id in args.ids:
        log.decide(example_id, "keep" if args.keep else "drop", reason=args.reason, edits=edits)
    log.save(args.decisions)
    print(f"{'kept' if args.keep else 'dropped'}: {', '.join(args.ids)}")
    return 0


def cmd_finalize(args: argparse.Namespace) -> int:
    candidates = read_examples(args.candidates)
    log = ReviewLog.load(args.decisions)
    kept, stats = apply_decisions(candidates, log)

    if stats["undecided"] and not args.allow_undecided:
        print(f"{stats['undecided']} candidates are not reviewed yet "
              "(finish, or pass --allow-undecided to leave them out).", file=sys.stderr)
        return 2

    dev, held = stratified_split(kept, args.holdout, args.seed)
    out = args.candidates.parent
    dev_path = out / f"{args.name}.jsonl"
    held_path = out / f"{args.name}_heldout.jsonl"
    write_examples(dev_path, dev)
    write_examples(held_path, held)

    generation_path = out / "generation_manifest.json"
    generation = load_json(generation_path) if generation_path.is_file() else {}
    funnel = generation.get("funnel", {})

    manifest = {
        "name": args.name,
        "created_at": datetime.now(UTC).isoformat(),
        "files": {
            dev_path.name: {"n": len(dev), "sha256": file_sha256(dev_path), "by_type": dict(Counter(e.type.value for e in dev))},
            held_path.name: {"n": len(held), "sha256": file_sha256(held_path), "by_type": dict(Counter(e.type.value for e in held))},
        },
        "split": {"holdout_fraction": args.holdout, "seed": args.seed, "stratified_by": "type"},
        "funnel": {
            "planned": sum(funnel.get("planned", {}).values()) or None,
            "generated": sum(funnel.get("generated", {}).values()) or None,
            "passed_filters": stats["candidates"],
            "kept_after_review": stats["kept"],
            "rejected_by_filter": funnel.get("rejected_by_reason"),
            "dropped_in_review": stats["drop_reasons"],
            "edited_in_review": stats["edited"],
        },
        "generation": {k: generation.get(k) for k in ("models", "prompt_versions", "seed")} if generation else None,
        "candidates_sha256": file_sha256(args.candidates),
        "decisions_sha256": file_sha256(args.decisions) if args.decisions.is_file() else None,
    }
    write_json(out / f"{args.name}_manifest.json", manifest)

    print(f"Wrote {dev_path} ({len(dev)}) and {held_path} ({len(held)}).")
    print("Use the held-out split only for final numbers, never for tuning.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    parser.add_argument("--candidates", type=Path, default=DATASET_DIR / "candidates.jsonl")
    parser.add_argument("--decisions", type=Path, default=DATASET_DIR / "review_decisions.json")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("status").set_defaults(func=cmd_status)
    sub.add_parser("review").set_defaults(func=cmd_review)

    decide = sub.add_parser("decide")
    decide.add_argument("ids", nargs="+")
    group = decide.add_mutually_exclusive_group(required=True)
    group.add_argument("--keep", action="store_true")
    group.add_argument("--drop", action="store_true")
    decide.add_argument("--reason", default="")
    decide.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                        help="Edit question, reference_answer or difficulty (with --keep).")
    decide.set_defaults(func=cmd_decide)

    finalize = sub.add_parser("finalize")
    finalize.add_argument("--name", default="v1")
    finalize.add_argument("--holdout", type=float, default=0.2)
    finalize.add_argument("--seed", type=int, default=13)
    finalize.add_argument("--allow-undecided", action="store_true")
    finalize.set_defaults(func=cmd_finalize)

    args = parser.parse_args()
    if not args.candidates.is_file():
        parser.error(f"candidates not found: {args.candidates}")
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
