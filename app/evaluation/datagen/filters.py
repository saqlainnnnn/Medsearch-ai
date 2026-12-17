"""
Automatic quality filters for generated questions.

Each filter returns a rejection reason or None. The cheap deterministic
checks run first, so the LLM-based ones (closed-book triviality,
unanswerable verification) only see survivors.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from app.evaluation.datagen.sampler import PageText
from app.evaluation.jsonutil import JSONExtractionError, extract_json_object
from app.evaluation.prompts import load_prompt
from app.evaluation.text import text_contains_quote, tokens
from app.llm.base import BaseLLM
from app.llm.cache import CachedLLM
from app.llm.exceptions import LLMError, LLMQuotaExceededError
from app.schemas.evaluation import EvalExample, QuestionType
from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)

MIN_QUOTE_WORDS = 4
MAX_SHARED_RUN = 7  # tokens; a longer run copied from the source is rejected
PARAPHRASE_MAX_OVERLAP = 0.5
NEAR_DUPLICATE_COSINE = 0.92

_STOPWORDS = frozenset(
    """a an the of in on at to for from by with and or but is are was were be been
    being do does did what which who whom whose when where why how this that these
    those it its as about into than then there their they them can could should
    would will may might must has have had not no yes if any all each per vs""".split()
)


# -----------------------------
# Deterministic checks
# -----------------------------

def check_evidence(
    example: EvalExample,
    pages: dict[tuple[str, int], PageText],
) -> str | None:
    """
    Every quote must appear (after normalization) on its stated page.
    Multi-hop questions must cite two different pages.
    """
    for ev in example.evidence:
        if len(ev.text.split()) < MIN_QUOTE_WORDS:
            return "quote_too_short"
        page = pages.get((ev.doc, ev.page))
        if page is None:
            return "quote_page_unknown"
        if not text_contains_quote(page.text, ev.text):
            return "quote_not_on_page"

    if example.type == QuestionType.MULTI_HOP:
        if len({(ev.doc, ev.page) for ev in example.evidence}) < 2:
            return "multi_hop_single_page"

    return None


def longest_shared_run(a: Sequence[str], b: Sequence[str]) -> int:
    """
    Length of the longest common contiguous token sequence.
    """
    best = 0
    previous = [0] * (len(b) + 1)
    for x in a:
        current = [0] * (len(b) + 1)
        for j, y in enumerate(b, start=1):
            if x == y:
                current[j] = previous[j - 1] + 1
                best = max(best, current[j])
        previous = current
    return best


def content_words(text: str) -> set[str]:
    return {t for t in tokens(text) if t not in _STOPWORDS and not t.isdigit()}


def check_copying(example: EvalExample) -> str | None:
    """
    Reject questions that lift phrases from their source passage; for
    paraphrase questions, also reject high content-word overlap.
    """
    sources = [p["text"] for p in example.meta.get("passages", [])]
    if not sources:
        return None

    question_tokens = tokens(example.question)
    for source in sources:
        if longest_shared_run(question_tokens, tokens(source)) > MAX_SHARED_RUN:
            return "copies_source"

    if example.type == QuestionType.PARAPHRASED:
        q_words = content_words(example.question)
        source_words = set().union(*(content_words(s) for s in sources))
        if q_words and len(q_words & source_words) / len(q_words) > PARAPHRASE_MAX_OVERLAP:
            return "paraphrase_overlap"

    return None


def find_near_duplicates(
    examples: Sequence[EvalExample],
    embed: Callable[[str], Sequence[float]],
    threshold: float = NEAR_DUPLICATE_COSINE,
) -> dict[str, str]:
    """
    Map each near-duplicate's id to the id of the earlier example it
    duplicates (cosine similarity of question embeddings > threshold).
    """
    vectors = [list(embed(e.question)) for e in examples]
    norms = [math.sqrt(sum(v * v for v in vec)) or 1.0 for vec in vectors]

    duplicates: dict[str, str] = {}
    kept: list[int] = []
    for i, example in enumerate(examples):
        match = None
        for j in kept:
            cosine = sum(a * b for a, b in zip(vectors[i], vectors[j], strict=True)) / (norms[i] * norms[j])
            if cosine > threshold:
                match = examples[j].id
                break
        if match:
            duplicates[example.id] = match
        else:
            kept.append(i)
    return duplicates


# -----------------------------
# LLM checks (batched)
# -----------------------------

def _llm_for(llm: BaseLLM, namespace: str) -> BaseLLM:
    return llm.with_namespace(namespace) if isinstance(llm, CachedLLM) else llm


@dataclass
class LLMCheckResult:
    rejected: dict[str, str]
    calls: int
    errors: int


def check_trivial(
    examples: Sequence[EvalExample],
    answerer: BaseLLM,
    grader: BaseLLM,
    batch_size: int = 10,
) -> LLMCheckResult:
    """
    Ask `answerer` each question with no context, then have `grader`
    compare its answer with the reference. Questions answered correctly
    from general knowledge don't test retrieval and are rejected.
    """
    closed_book = load_prompt("closed_book_v1")
    grade = load_prompt("grade_closed_book_v1")
    rejected: dict[str, str] = {}
    calls = errors = 0

    for start in range(0, len(examples), batch_size):
        logger.info("Triviality check: batch %d/%d", start // batch_size + 1, -(-len(examples) // batch_size))
        batch = list(examples[start : start + batch_size])
        ids = {str(i): ex for i, ex in enumerate(batch, start=1)}
        try:
            calls += 1
            answers_raw = extract_json_object(
                _llm_for(answerer, f"closed_book:{batch[0].id}").complete(
                    closed_book.render(
                        questions="\n".join(f"{i}. {ex.question}" for i, ex in ids.items())
                    )
                ).text
            )
            answers = {str(a["id"]): str(a.get("answer", "")) for a in answers_raw.get("answers", [])}

            calls += 1
            items = "\n\n".join(
                f"ID {i}\nQUESTION: {ex.question}\nREFERENCE: {ex.reference_answer}\n"
                f"CANDIDATE: {answers.get(i, 'I dont know')}"
                for i, ex in ids.items()
            )
            grades_raw = extract_json_object(
                _llm_for(grader, f"grade:{batch[0].id}").complete(grade.render(items=items)).text
            )
            for g in grades_raw.get("grades", []):
                ex = ids.get(str(g.get("id")))
                if ex is not None and g.get("correct") is True:
                    rejected[ex.id] = "answerable_closed_book"
        except LLMQuotaExceededError:
            raise
        except (LLMError, JSONExtractionError, KeyError, TypeError) as exc:
            errors += 1
            logger.warning("Triviality check failed for batch at %s: %s", batch[0].id, exc)

    return LLMCheckResult(rejected=rejected, calls=calls, errors=errors)


def check_unanswerable(
    examples: Sequence[EvalExample],
    retrieve: Callable[[str], Sequence[RetrievedChunk]],
    checker: BaseLLM,
    batch_size: int = 4,
) -> LLMCheckResult:
    """
    For each supposedly unanswerable question, retrieve passages with
    the production search and ask `checker` whether they answer it. If
    they do, the label is wrong and the question is rejected.
    """
    prompt = load_prompt("check_unanswerable_v1")
    rejected: dict[str, str] = {}
    calls = errors = 0

    for start in range(0, len(examples), batch_size):
        logger.info("Unanswerable check: batch %d/%d", start // batch_size + 1, -(-len(examples) // batch_size))
        batch = list(examples[start : start + batch_size])
        ids = {str(i): ex for i, ex in enumerate(batch, start=1)}
        blocks = []
        for i, ex in ids.items():
            passages = "\n".join(f"- {c.chunk.content}" for c in retrieve(ex.question))
            blocks.append(f"ID {i}\nQUESTION: {ex.question}\nPASSAGES:\n{passages}")
        try:
            calls += 1
            result = extract_json_object(
                _llm_for(checker, f"unanswerable:{batch[0].id}").complete(
                    prompt.render(items="\n\n".join(blocks))
                ).text
            )
            for r in result.get("results", []):
                ex = ids.get(str(r.get("id")))
                if ex is not None and r.get("answerable") is True:
                    rejected[ex.id] = "answerable_after_all"
        except LLMQuotaExceededError:
            raise
        except (LLMError, JSONExtractionError, KeyError, TypeError) as exc:
            errors += 1
            logger.warning("Unanswerable check failed for batch at %s: %s", batch[0].id, exc)

    return LLMCheckResult(rejected=rejected, calls=calls, errors=errors)
