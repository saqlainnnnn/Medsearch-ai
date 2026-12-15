"""
Interactive MedSearch demo.

Loads the persisted index from settings.index_dir if it exists and is
compatible, otherwise ingests every PDF in settings.raw_data_dir and
saves a new index.

    python -m scripts.demo            # load or build
    python -m scripts.demo --rebuild  # force re-ingestion
    python -m scripts.demo -q "What is the HbA1c target?"   # one-shot
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from app.bootstrap import build_retrieval_components
from app.config.settings import settings
from app.core.logging import setup_logging
from app.graph.builder import build_graph
from app.llm.factory import create_llm
from app.retrieval.reranker.cross_encoder import CrossEncoderReranker
from app.schemas.api import Citation, MedicalAnswer
from app.schemas.retrieval import SearchQuery
from app.services.generation import GenerationService
from app.services.search import SearchService

RULE = "=" * 80


def format_citation(citation: Citation) -> str:
    if citation.page_number is None:
        pages = "page n/a"
    elif citation.page_end and citation.page_end != citation.page_number:
        pages = f"pp. {citation.page_number}-{citation.page_end}"
    else:
        pages = f"p. {citation.page_number}"

    section = f" | {citation.section}" if citation.section else ""
    return f"[{citation.context_index}] {citation.source_title} | {pages}{section}"


def print_answer(answer: MedicalAnswer, elapsed: float) -> None:
    print(f"\n{RULE}\nANSWER  ({elapsed:.1f}s)\n{RULE}")
    print(answer.answer)
    print(f"\n{RULE}\nSOURCES\n{RULE}")
    if not answer.citations:
        print("No passages cited.")
    for citation in answer.citations:
        print(format_citation(citation))
    print(RULE)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rebuild", action="store_true", help="Re-ingest and rebuild the index.")
    parser.add_argument("-q", "--question", help="Ask one question and exit.")
    args = parser.parse_args()

    setup_logging()
    logging.getLogger("httpx").setLevel(logging.WARNING)

    print(f"{RULE}\nMedSearch AI Demo\n{RULE}")

    print("\nLoading embedding model...")
    components = build_retrieval_components(settings)

    started = time.perf_counter()
    manifest, built = components.indexing.load_or_build(
        Path(settings.raw_data_dir),
        rebuild=args.rebuild,
    )
    action = "Built" if built else "Loaded"
    print(
        f"{action} index in {time.perf_counter() - started:.1f}s: "
        f"{manifest.chunk_count} chunks from {len(manifest.documents)} documents "
        f"({manifest.embedding_model}, {manifest.chunker.chunk_size} "
        f"{manifest.chunker.unit}/chunk)"
    )
    for doc in manifest.documents:
        print(f"  - {doc.title}: {doc.page_count} pages, {doc.chunk_count} chunks")

    print("\nLoading reranker...")
    search = SearchService(
        retrieval_pipeline=components.pipeline,
        reranker=CrossEncoderReranker(settings.reranker_model),
    )

    generation = GenerationService(llm=create_llm(settings))
    print(f"LLM: {settings.llm_provider} / {settings.llm_model}")

    graph = build_graph(
        search_service=search,
        generation_service=generation,
    )

    def ask(question: str) -> None:
        started = time.perf_counter()
        result = graph.invoke(
            {
                "query": SearchQuery(query=question),
                "retrieval_result": None,
                "answer": None,
            }
        )
        print_answer(result["answer"], time.perf_counter() - started)

    if args.question:
        ask(args.question)
        return

    print(f"\n{RULE}\nAsk a question. Type 'q' to quit.\n{RULE}")

    while True:
        try:
            question = input("\n> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break

        if not question:
            continue

        if question.lower() in {"q", "quit", "exit"}:
            break

        try:
            ask(question)
        except Exception as exc:  # keep the REPL alive; details are logged
            logging.getLogger(__name__).exception("Query failed")
            print(f"\nERROR: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
