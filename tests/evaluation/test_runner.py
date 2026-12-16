import json

import pytest

from app.core.timing import timed
from app.evaluation.judge import AnswerJudge
from app.evaluation.metrics import agreement
from app.evaluation.report import render_markdown
from app.evaluation.runner import (
    GenerationEvaluator,
    RetrievalConfig,
    check_thresholds,
    evaluate_retrieval,
    flatten_summary,
    parse_thresholds,
)
from app.llm.exceptions import LLMError, LLMQuotaExceededError
from app.schemas.document import Chunk
from app.schemas.evaluation import EvalExample, Evidence, QuestionType
from app.schemas.retrieval import RetrievalResult, RetrievedChunk, RetrieverType, SearchQuery
from tests.evaluation.fakes import ScriptedLLM

DOC_ID = "00000000-0000-0000-0000-000000000001"

RELEVANT = "Metformin is the preferred initial pharmacologic agent for type two diabetes in adults."
FILLER = [
    "Retinal screening should be repeated every one to two years in stable patients.",
    "Foot examinations identify neuropathy and peripheral arterial disease early on.",
    "Statin therapy lowers cardiovascular risk across a broad range of ages today.",
    "Blood pressure targets differ according to albuminuria and kidney function status.",
]


def chunk(text: str, index: int, doc: str = "Guide", page: int = 1) -> Chunk:
    return Chunk(
        document_id=DOC_ID,
        chunk_index=index,
        content=text,
        token_count=len(text.split()),
        source_title=doc,
        page_number=page,
    )


def search_with(ranking: list[str]):
    """Search fn returning chunks in the given order (by text)."""

    def search(query: SearchQuery) -> RetrievalResult:
        with timed("bm25"):
            pass
        return RetrievalResult(
            query=query,
            retrieved_chunks=[
                RetrievedChunk(chunk=chunk(t, i), retrieval_score=1.0, rank=i + 1, retriever=RetrieverType.HYBRID)
                for i, t in enumerate(ranking)
            ],
            retriever=RetrieverType.HYBRID,
            latency_ms=1.0,
        )

    return search


def example(qid: str, qtype: QuestionType = QuestionType.FACTUAL, answerable: bool = True) -> EvalExample:
    return EvalExample(
        id=qid,
        question="What is the first-line drug?",
        reference_answer="Metformin." if answerable else "The documents do not contain this information.",
        evidence=[Evidence(doc="Guide", page=1, text=RELEVANT)] if answerable else [],
        type=qtype,
        difficulty="easy",
        answerable=answerable,
    )


# -----------------------------
# Retrieval
# -----------------------------


def test_retrieval_metrics_per_type_and_overall() -> None:
    config = RetrievalConfig("t", search_with([FILLER[0], RELEVANT, FILLER[1]]))
    examples = [
        example("a"),
        example("b", QuestionType.NUMERIC),
        example("u", QuestionType.UNANSWERABLE, answerable=False),
    ]

    result = evaluate_retrieval(examples, config, ks=(1, 3))

    overall = result["metrics"]["overall"]
    assert overall["n"] == 2  # unanswerable skipped
    assert overall["@1"]["recall_at_k"] == 0.0
    assert overall["@3"]["recall_at_k"] == 1.0
    assert overall["@3"]["mrr"] == 0.5
    assert result["metrics"]["numeric"]["n"] == 1
    assert result["examples"][0]["first_relevant_rank"] == 2
    assert result["examples"][0]["retrieved"][1]["matches"] == [0]
    assert result["latency_ms"]["total"]["n"] == 2
    assert result["latency_ms"]["bm25"]["n"] == 2


def test_wrong_document_does_not_count() -> None:
    def search(query: SearchQuery) -> RetrievalResult:
        return RetrievalResult(
            query=query,
            retrieved_chunks=[
                RetrievedChunk(chunk=chunk(RELEVANT, 0, doc="Other"), retrieval_score=1.0, rank=1, retriever=RetrieverType.HYBRID)
            ],
            retriever=RetrieverType.HYBRID,
            latency_ms=1.0,
        )

    result = evaluate_retrieval([example("a")], RetrievalConfig("t", search), ks=(1,))

    assert result["metrics"]["overall"]["@1"]["hit_rate"] == 0.0


# -----------------------------
# Generation
# -----------------------------


def judge_output(is_refusal: bool, supported: bool = True) -> str:
    claims = [] if is_refusal else [
        {"text": "x", "citations": [1], "supported_by_citations": supported, "supported_by_any_passage": True}
    ]
    return json.dumps({"claims": claims, "is_refusal": is_refusal, "relevance": 5, "correctness": None if is_refusal else 5})


def make_evaluator(sut_respond, judge_respond) -> GenerationEvaluator:
    return GenerationEvaluator(
        search=search_with([RELEVANT, FILLER[0], FILLER[1]]),
        sut_llm=ScriptedLLM(sut_respond, model="sut"),
        judge=AnswerJudge(ScriptedLLM(judge_respond, model="judge")),
        final_k=2,
    )


def test_generation_scores_answerable_and_unanswerable() -> None:
    def sut(prompt: str) -> str:
        return "Not in the documents." if "drug Z" in prompt else "Metformin [1]."

    def judge(prompt: str) -> str:
        return judge_output(is_refusal="Not in the documents" in prompt.split("SYSTEM ANSWER:")[1])

    examples = [example("a"), example("u", QuestionType.UNANSWERABLE, answerable=False)]
    examples[1] = examples[1].model_copy(update={"question": "What dose of drug Z?"})
    evaluator = make_evaluator(sut, judge)

    result = evaluator.evaluate(examples)

    overall = result["metrics"]["overall"]
    assert overall["faithfulness"] == 1.0
    assert overall["citation_precision"] == 1.0
    assert overall["citation_recall"] == 1.0
    assert overall["refusal_accuracy"] == 1.0
    assert overall["false_refusal_rate"] == 0.0
    assert overall["correctness"] == 1.0
    assert result["usage"]["sut"]["calls"] == 2
    assert result["usage"]["judge"]["calls"] == 2
    record = result["examples"][0]
    assert record["cited"] == [1]
    assert len(record["contexts"]) == 2  # truncated to final_k
    assert "llm" not in result["latency_ms"] or result["latency_ms"]["llm"]["n"] == 2


def test_citing_a_non_evidence_chunk_lowers_citation_precision() -> None:
    evaluator = make_evaluator(lambda p: "Metformin [1][2].", lambda p: judge_output(False))

    result = evaluator.evaluate([example("a")])

    assert result["metrics"]["overall"]["citation_precision"] == 0.5
    assert result["metrics"]["overall"]["citation_recall"] == 1.0


def test_sut_failure_is_recorded_not_raised() -> None:
    def sut(prompt: str) -> str:
        raise LLMError("down")

    evaluator = make_evaluator(sut, lambda p: judge_output(False))

    result = evaluator.evaluate([example("a")])

    assert result["metrics"]["overall"]["n_errors"] == 1
    assert result["examples"][0]["error"].startswith("generation")


def test_bad_judge_output_is_recorded() -> None:
    evaluator = make_evaluator(lambda p: "Metformin [1].", lambda p: "garbage")

    result = evaluator.evaluate([example("a")])

    assert result["examples"][0]["error"].startswith("judge")
    assert result["metrics"]["overall"]["n_judged"] == 0


def test_quota_exhaustion_propagates() -> None:
    def judge(prompt: str) -> str:
        raise LLMQuotaExceededError("quota", retry_after_seconds=3600)

    evaluator = make_evaluator(lambda p: "Metformin [1].", judge)

    with pytest.raises(LLMQuotaExceededError):
        evaluator.evaluate([example("a")])


# -----------------------------
# Summary, thresholds, report
# -----------------------------


def run_results() -> dict:
    retrieval = evaluate_retrieval([example("a")], RetrievalConfig("hybrid", search_with([RELEVANT])), ks=(1, 5))
    generation = make_evaluator(lambda p: "Metformin [1].", lambda p: judge_output(False)).evaluate([example("a")])
    return {
        "run": {
            "run_id": "r1",
            "note": "",
            "git": {"sha": "abcdef1234567", "dirty": False},
            "dataset": {"path": "d.jsonl", "sha256": "0" * 64, "n_examples": 1},
            "config": {"embedding_model": "e", "reranker_model": "r", "candidate_k": 30, "final_k": 5, "match_ngram": 5, "match_threshold": 0.6},
            "models": {"sut": {"model": "sut"}, "judge": {"model": "judge"}},
            "judge_prompt": {"name": "judge_answer_v1", "sha256": "f" * 64},
        },
        "retrieval": [retrieval],
        "generation": {"config": "hybrid", **generation},
    }


def test_flatten_summary_names() -> None:
    summary = flatten_summary(run_results())

    assert summary["hybrid.recall@1"] == 1.0
    assert summary["hybrid.mrr@5"] == 1.0
    assert summary["generation.faithfulness"] == 1.0


def test_thresholds() -> None:
    summary = {"a.recall@5": 0.6, "generation.false_refusal_rate": 0.2}

    assert check_thresholds(summary, {"a.recall@5": 0.5}) == []
    assert check_thresholds(summary, {"a.recall@5": 0.7}) == ["a.recall@5 = 0.600 < 0.700"]
    assert check_thresholds(summary, {"generation.false_refusal_rate": 0.1}) == [
        "generation.false_refusal_rate = 0.200 > 0.100"
    ]
    assert check_thresholds(summary, {"typo": 0.1}) == ["typo: not produced by this run"]


@pytest.mark.parametrize("bad", ["recall", "=0.5", "x=abc"])
def test_parse_thresholds_rejects_bad_specs(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_thresholds([bad])


def test_markdown_report_renders_all_sections() -> None:
    markdown = render_markdown(run_results())

    assert "| hybrid | 1 | 1.000 |" in markdown
    assert "## Generation" in markdown
    assert "| **overall** | 1 |" in markdown
    assert "| sut | 1 |" in markdown


# -----------------------------
# Agreement
# -----------------------------


def test_agreement_and_kappa() -> None:
    observed, kappa = agreement([True, True, False, False], [True, False, False, False])

    assert observed == 0.75
    assert kappa == pytest.approx(0.5)


def test_kappa_undefined_when_both_constant() -> None:
    assert agreement([True, True], [True, True]) == (1.0, None)
    assert agreement([], []) == (None, None)


# -----------------------------
# Tracing
# -----------------------------


def test_each_retrieval_example_is_a_tagged_trace_with_scores(recording_tracer) -> None:
    tracer = recording_tracer
    examples = [example("a"), example("u", QuestionType.UNANSWERABLE, answerable=False)]

    evaluate_retrieval(
        examples, RetrievalConfig("hybrid", search_with([RELEVANT, *FILLER])), ks=(1, 5),
        trace_tags=["eval", "run:r1"],
    )

    (trace,) = tracer.traces  # unanswerable skipped
    assert trace.name == "eval.retrieval"
    assert trace.tags == ["eval", "run:r1", "retrieval", "config:hybrid"]
    assert trace.metadata["example_id"] == "a"
    assert trace.scores["recall@5"] == 1.0
    assert set(trace.scores) == {"recall@5", "precision@5", "mrr@5", "hit_rate@5", "ndcg@5"}
    assert [c.name for c in trace.children] == ["bm25"]  # stage spans nest
    assert trace.output["first_relevant_rank"] == 1


def test_generation_traces_carry_judge_scores(recording_tracer) -> None:
    tracer = recording_tracer
    evaluator = GenerationEvaluator(
        search=search_with([RELEVANT, FILLER[0]]),
        sut_llm=ScriptedLLM(lambda p: "Metformin [1].", model="sut"),
        judge=AnswerJudge(ScriptedLLM(lambda p: judge_output(False), model="judge")),
        final_k=2,
        trace_tags=["eval", "run:r1"],
        config_name="hybrid_rerank",
    )

    evaluator.evaluate([example("a")])

    (trace,) = tracer.traces
    assert trace.tags == ["eval", "run:r1", "generation", "config:hybrid_rerank"]
    assert trace.scores["faithfulness"] == 1.0
    assert trace.scores["citation_precision"] == 1.0
    assert trace.scores["is_refusal"] == 0.0
    assert trace.output["cited"] == [1]


def test_quota_error_inside_a_trace_still_propagates(recording_tracer) -> None:
    tracer = recording_tracer

    def sut(prompt: str) -> str:
        raise LLMQuotaExceededError("quota", retry_after_seconds=3600)

    evaluator = GenerationEvaluator(
        search=search_with([RELEVANT]),
        sut_llm=ScriptedLLM(sut, model="sut"),
        judge=AnswerJudge(ScriptedLLM(lambda p: judge_output(False), model="judge")),
        final_k=1,
    )

    with pytest.raises(LLMQuotaExceededError):
        evaluator.evaluate([example("a")])
    assert tracer.traces[0].error.startswith("LLMQuotaExceededError")
