"""
Index management.

    python -m app.cli ingest                 # add new/changed PDFs, drop removed ones
    python -m app.cli ingest --full          # re-ingest everything
    python -m app.cli index list             # versions, newest last, * = current
    python -m app.cli index rollback         # make the previous version current
    python -m app.cli index rollback <name>  # make a specific version current

A process that already loaded an index (the demo, an eval run) keeps it;
restart it to pick up a new current version.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.config.settings import Settings, settings
from app.indexing.exceptions import IndexStoreError
from app.indexing.store import IndexStore


def _store(config: Settings) -> IndexStore:
    return IndexStore(Path(config.index_dir), keep_versions=config.index_keep_versions)


def cmd_ingest(args: argparse.Namespace, config: Settings) -> int:
    from app.bootstrap import build_retrieval_components
    from app.core.logging import setup_logging

    setup_logging(default_format="text")
    components = build_retrieval_components(config)
    result = components.indexing.update(args.source_dir, full=args.full)
    changes = result.changes

    if not result.written:
        print(f"Index {result.manifest.version} is up to date ({len(changes.unchanged)} documents).")
        return 0

    print(f"New index version {result.manifest.version}"
          f"{' (full rebuild)' if changes.full_rebuild else ''}:")
    for label, names in (("added", changes.added), ("updated", changes.updated),
                         ("removed", changes.removed), ("unchanged", changes.unchanged)):
        if names:
            print(f"  {label:9} {len(names)}: {', '.join(names)}")
    for before, after in changes.renamed.items():
        print(f"  renamed   {before} -> {after} (reused, not re-embedded)")
    for skipped, kept in result.duplicates.items():
        print(f"  skipped   {skipped} (identical to {kept})")
    print(f"  {result.manifest.chunk_count} chunks, {result.manifest.parent_count} parents")
    return 0


def cmd_list(args: argparse.Namespace, config: Settings) -> int:
    versions = _store(config).list_versions()
    if not versions:
        print(f"No index versions in {config.index_dir}.")
        return 0
    for v in versions:
        m = v.manifest
        if m is None:
            print(f"{'*' if v.is_current else ' '} {v.name}  (unreadable manifest)")
            continue
        c = m.changes
        change = "full build" if c.full_rebuild else (
            f"+{len(c.added)} ~{len(c.updated)} -{len(c.removed)}"
            + (f" >{len(c.renamed)}" if c.renamed else "")
        )
        print(
            f"{'*' if v.is_current else ' '} {v.name}  {m.created_at:%Y-%m-%d %H:%M}  "
            f"{len(m.documents)} docs  {m.chunk_count} chunks  {m.parent_count} parents  "
            f"{m.chunker.name}  {change}"
        )
    return 0


def cmd_rollback(args: argparse.Namespace, config: Settings) -> int:
    store = _store(config)
    before = store.current_version()
    after = store.rollback(args.version)
    print(f"Current index: {before} -> {after}. Running processes keep their loaded index until restarted.")
    return 0


def main(argv: list[str] | None = None, config: Settings = settings) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.cli",
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("\n\n", 1)[1],
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="Update the index from the source PDFs.")
    ingest.add_argument("--source-dir", type=Path, default=Path(config.raw_data_dir))
    ingest.add_argument("--full", action="store_true", help="Re-ingest every file.")
    ingest.set_defaults(func=cmd_ingest)

    index = sub.add_parser("index", help="Inspect or roll back index versions.")
    index_sub = index.add_subparsers(dest="index_command", required=True)
    index_sub.add_parser("list").set_defaults(func=cmd_list)
    rollback = index_sub.add_parser("rollback")
    rollback.add_argument("version", nargs="?", help="Version to make current (default: the previous one).")
    rollback.set_defaults(func=cmd_rollback)

    args = parser.parse_args(argv)
    try:
        return args.func(args, config)
    except IndexStoreError as exc:  # includes not-found and mismatch
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
