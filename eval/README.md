# Evaluation

Everything needed to measure MedSearch AI's retrieval and answers on a
fixed, versioned question set. Commands run from the repo root with the
virtualenv active. Every LLM call is cached in `eval/.cache/llm`, so any
command can be interrupted (for example by a daily quota) and rerun to
resume.

## 1. Build the dataset

```bash
python -m eval.generate_dataset --target 150    # candidates + report
python -m eval.review review                     # keep / drop / edit, resumable
python -m eval.review finalize                   # v1.jsonl + v1_heldout.jsonl
```

**Sampling.** Pages come from the same PDF loader and cleaner as
ingestion. Pages that are mostly a table of contents, reference list or
table fragment are not eligible. Passages are allocated to documents in
proportion to their eligible pages, with a floor of 8% per document, so
a short document is still covered. Numeric questions get the passages
densest in numbers.

**Question types.**

| Type | Share | What it tests |
|---|---:|---|
| factual | 40% | Basic lookup |
| paraphrased | 15% | Wording far from the source (the "HbA1c" vs "A1C" gap) |
| multi_hop | 15% | Needs two passages from different pages |
| numeric | 10% | Exact values |
| unanswerable | 15% | Plausible but not in the corpus: should be refused |
| follow_up | 5% | Depends on an earlier turn |

**Labels are quotes, not chunk IDs.** Each example stores
`{doc, page, text}` evidence. Relevance is recomputed against whatever
chunks the current index holds, so the dataset survives re-chunking.

**Automatic filters**, in order. The rejected file records which filter
dropped each question.

1. The quote must appear verbatim on the cited page after normalization,
   and be at least 4 words long. Multi-hop evidence must span two pages.
2. The question must not copy the source: no shared run of more than 7
   words. Paraphrased questions must also have low word overlap.
3. Near-duplicate questions are dropped (embedding cosine > 0.92).
4. Closed-book triviality: a model answers without the documents, and
   the judge grades that answer against the reference. Questions it gets
   right test general knowledge, not retrieval, so they are dropped.
5. Unanswerable questions are dropped if the judge, shown the top 3
   retrieved passages, finds that they answer the question after all.

**Human review** follows. `finalize` refuses to run while candidates are
undecided, then freezes a stratified 20% held-out split (seed 13). Use
the held-out split only for final numbers, never for tuning. The manifest
records the whole funnel: planned → generated → passed filters → kept.

**Models.** Generation uses `qwen/qwen3.8-27b`. The judge is
`openai/gpt-oss-120b` at temperature 0. The system under test is
whatever `LLM_MODEL` the app uses. Three different models, so no model
grades its own output.

## 2. Run the evaluation

```bash
python -m eval.run_eval                       # all configs + generation
python -m eval.run_eval --retrieval-only      # no LLM calls, ~1 min
python -m eval.run_eval --fail-under hybrid_rerank.recall@5=0.7 --fail-under generation.faithfulness=0.8
```

### Retrieval

Four configs run on the same loaded index. Only the retriever or the
reranker changes between them.

| Config | First stage | Second stage |
|---|---|---|
| `bm25` | BM25 | – |
| `dense` | bge-small + FAISS | – |
| `hybrid` | BM25 + dense, RRF | – |
| `hybrid_rerank` | hybrid, top 30 | cross-encoder |
| `hybrid_rerank_parent` | hybrid, top 30 | cross-encoder, then each hit replaced by its parent passage (deduplicated) |

`hybrid_rerank_parent` runs when the index was built with
`CHUNKER=section`. Parent passages are about 4x larger than chunks, so
compare it at equal context budget: the results table reports
`Tokens@k`, the context tokens the top k results would cost.

Metrics are reported at k ∈ {1, 3, 5, 10}, overall and per question type.

- **recall@k**: share of evidence quotes matched in the top k.
- **precision@k**: share of the top k that match some quote.
- **MRR@k**: reciprocal rank of the first match.
- **nDCG@k**: binary gain, credited only for newly covered evidence, so
  overlapping chunks don't inflate it.
- **hit@k**: any match in the top k.

**When a chunk counts as relevant.** Both texts are NFKC-normalized and
lowercased, and hyphenation across line breaks is rejoined. A chunk is
relevant to a quote when at least **60%** of the quote's tokens fall
inside 5-grams the chunk also contains, and the chunk comes from the
quote's document. The 0.6 threshold lets a quote that straddles a chunk
boundary still count for the chunk holding most of it. The 5-gram
requirement keeps chunks that merely share common words from matching.
Both values are written into every results file.

Unanswerable questions have no evidence and are excluded from retrieval
metrics. Follow-ups are sent without their history, because the app has
no conversation memory. That gap is part of what they measure.

### Generation

Generation is evaluated on the production config: `hybrid_rerank`
with `FINAL_TOP_K` contexts, or `hybrid_rerank_parent` with
`PARENT_TOP_K` passages when `PARENT_CHILD_RETRIEVAL` is on. One judge call per answer, with a fixed, versioned prompt
(`app/evaluation/prompts/judge_answer_v1.txt`) at temperature 0. The
prompt's SHA-256 is stored with the results.

| Metric | Definition | Computed over |
|---|---|---|
| faithfulness | claims supported by the passages they cite | substantive answers |
| groundedness | claims supported by any retrieved passage | substantive answers |
| answer relevance | judge 1–5, rescaled to 0–1 | answerable |
| correctness | judge 1–5 vs reference answer, rescaled | answerable |
| citation precision / recall | cited chunks vs labelled evidence (deterministic, no LLM) | substantive answers |
| refusal accuracy | unanswerable questions the system declined | unanswerable |
| false refusal rate | answerable questions the system declined | answerable |

The gap between groundedness and faithfulness measures mis-citation: the
fact was in the context, but the answer pointed at the wrong passage.

**Latency.** p50 and p95 per stage (`embed_query`, `bm25`, `dense`,
`rrf`, `rerank`, `llm`) and end to end. Token usage is reported per role,
along with how many calls the cache served.

**Output.** `eval/results/<UTC time>-<git sha>.json` holds the config,
git SHA and dirty flag, dataset SHA-256, models, prompt hash and every
per-example record. A `.md` table sits next to it.

Why one combined judge call rather than one per metric: Groq's free
tier allows about 100 requests per model per day. Separate calls would
be cleaner, but a single run would take days. The cost of combining is
measured in step 3 rather than assumed.

## 3. Validate the judge

```bash
python -m eval.validate_judge sample eval/results/<run>.json
python -m eval.validate_judge label      # blind to the judge's verdicts
python -m eval.validate_judge report
```

The script samples 20 judged answers, about a quarter of them refusals.
For each answer, a person labels "is this a refusal?" and, for every
claim, "is it supported by the cited passages?". The report gives raw
agreement and Cohen's κ (chance-corrected; important because most claims
are supported). The labeller works on the judge's own claim split, so
errors in how the judge splits an answer into claims are not measured.

## Limitations

- The questions are LLM-generated and then human-reviewed. They are
  cleaner and more literal than real user questions.
- The corpus is three PDFs. Absolute numbers will not transfer;
  comparisons between configs on the same set are the point.
- At about 100 questions, differences of a few points between configs
  are within noise. Per-type rows with n < 10 are anecdotes.
