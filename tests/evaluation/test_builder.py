import json
import re

from app.evaluation.datagen.builder import DatasetBuilder
from app.evaluation.datagen.sampler import PageText
from tests.evaluation.fakes import ScriptedLLM

SENTENCES = [
    "Structured education improves glycemic control in adults with type 2 diabetes.",
    "Annual dilated eye examinations are recommended for every adult with diabetes.",
    "Physical activity of 150 minutes per week improves insulin sensitivity substantially.",
    "Blood pressure targets below 140 over 90 reduce cardiovascular events in most adults.",
]


def make_pages() -> list[PageText]:
    pages = []
    for doc, n in (("Guide", 12), ("Survey", 6)):
        for i in range(1, n + 1):
            text = " ".join(SENTENCES[(i + j) % 4] for j in range(16))
            pages.append(PageText(doc=doc, page=i, text=text, raw=text))
    return pages


def generator_respond(prompt: str) -> str:
    """Quote the first 8 words of each passage, so quote checks pass."""
    if "Write" in prompt and "questions that a real user" in prompt:
        n = int(re.search(r"Write (\d+) questions", prompt).group(1))
        return json.dumps({"items": [{"question": f"Unknown drug dose {i} for rare condition?", "why_unanswerable": "x"} for i in range(n)]})
    if "pairs of passages" in prompt:
        items = []
        for qid, a, b in re.findall(r"^(Q\d+):\nA \(document: [^)]*\): (.*)\nB \(document: [^)]*\): (.*)$", prompt, flags=re.MULTILINE):
            items.append({"pair_id": qid, "question": f"Multi {qid} {len(items)} {a[:3]}?", "reference_answer": "Both.",
                          "evidence": [{"passage": "A", "quote": " ".join(a.split()[:8])}, {"passage": "B", "quote": " ".join(b.split()[:8])}]})
        return json.dumps({"items": items})
    items = []
    for pid, text in re.findall(r"^(P\d+) \(document: [^)]*\):\n(.*)$", prompt, flags=re.MULTILINE):
        item = {"passage_id": pid, "question": f"Question {pid} number {len(prompt) % 997} {text[:15]}?",
                "reference_answer": "Answer.", "evidence": [" ".join(text.split()[:8])]}
        if "FOLLOW-UP" in prompt:
            item |= {"first_question": "First?", "first_answer": "First answer."}
        items.append(item)
    return json.dumps({"items": items})


def test_builder_end_to_end_with_fakes() -> None:
    counter = iter(range(10_000))

    def embed(question: str) -> list[float]:
        # Every question gets its own direction, so no near-duplicates.
        i = next(counter)
        return [1.0 if j == i % 64 else 0.0 for j in range(64)]

    closed_book = ScriptedLLM(lambda p: json.dumps({"answers": []}))
    judge = ScriptedLLM(lambda p: json.dumps({"grades": [], "results": []}))

    builder = DatasetBuilder(
        pages=make_pages(),
        generator_llm=ScriptedLLM(generator_respond),
        judge_llm=judge,
        closed_book_llm=closed_book,
        embed=embed,
        retrieve=lambda q: [],
        seed=7,
    )

    result = builder.build(target=20, oversample=1.0)

    funnel = result.funnel
    assert sum(funnel["planned"].values()) == 20
    assert sum(funnel["kept"].values()) == len(result.candidates)
    assert len(result.candidates) + len(result.rejected) + len(result.generation_failures) == 20
    assert {"factual", "unanswerable", "multi_hop"} <= set(funnel["kept"])
    assert result.llm_calls["generate"] >= 6
    # Every kept answerable question's quotes are on their pages.
    pages = {(p.doc, p.page): p.text for p in make_pages()}
    for ex in result.candidates:
        for ev in ex.evidence:
            assert ev.text in pages[(ev.doc, ev.page)]


def test_builder_rejects_corpus_without_eligible_pages() -> None:
    import pytest

    pages = [PageText(doc="D", page=1, text="Too short.", raw="Too short.")]
    builder = DatasetBuilder(pages, ScriptedLLM(str), ScriptedLLM(str), ScriptedLLM(str), lambda q: [1.0], lambda q: [])

    with pytest.raises(ValueError, match="eligible"):
        builder.build(target=5)
