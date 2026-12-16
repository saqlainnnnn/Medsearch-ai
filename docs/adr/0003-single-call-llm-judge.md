# 0003. One combined LLM-judge call per answer, validated against human labels

- Status: Accepted
- Date: 2026-12-15

## Context

The generation metrics (faithfulness, groundedness, answer relevance, correctness, refusal detection) are usually computed with one LLM call per metric. The available budget is Groq's free tier: about 100 requests per model per day and 8k tokens per minute. With 150 questions and four or five metric calls each, one run would take a week of quota.

There is also a circularity risk: a model judging its own answers, or questions written by the model that answers them.

## Decision

- **One judge call per answer** with a fixed, versioned prompt (`judge_answer_v1.txt`) at temperature 0, in JSON mode. The call does all of the following:
  - splits the answer into claims;
  - marks each claim as supported by its cited passages and/or by any passage;
  - flags refusals;
  - scores relevance and correctness against the reference.
- **Metrics are computed in code** from that structured output:
  - faithfulness: share of claims supported by the passages they cite;
  - groundedness: share supported by any retrieved passage.
- **Citation precision and recall** need no LLM: they compare cited chunks with the labelled evidence.
- **Three different models**: `qwen/qwen3.8-27b` writes questions, the app's `LLM_MODEL` (`openai/gpt-oss-20b`) answers, and `openai/gpt-oss-120b` judges.
- **The prompt's SHA-256** is stored with every result.
- **The judge is validated, not assumed.** `eval/validate_judge.py` samples 20 judged answers. A person labels them blind to the judge's verdicts, and the report gives agreement and Cohen's κ.

## Consequences

- A full run fits in one day's quota. Every call is cached on disk, so an interrupted run resumes without spending quota again.
- A combined prompt may be worse at each sub-task than a focused one. That cost is measured (κ) rather than argued about.
- The human labels use the judge's own claim split, so errors in how the judge splits an answer into claims are not measured.
- Swapping the judge model or prompt invalidates comparisons with earlier runs; the stored hash makes that visible.

## Alternatives considered

- **RAGAS / per-metric calls.** Standard, but 4–5× the calls; infeasible on the free tier.
- **Paid API.** Ruled out by the budget decision ("stay on free tier").
- **No LLM judge** (only citation and retrieval metrics). Cheap, but cannot detect unsupported claims, which is the main failure mode for medical RAG.
