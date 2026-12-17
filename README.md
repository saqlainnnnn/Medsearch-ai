# MedSearch AI

Question answering over medical guideline PDFs, with every claim cited to a page.

- **Hybrid retrieval:** BM25 + dense search, fused with RRF and reranked by a cross-encoder.
- **Grounded answers:** answers are generated only from the retrieved passages, with `[n]` citations, and the system refuses when the documents don't say.
- **Measured, not assumed:** an evaluation harness checks every component, with a versioned question set and a validated LLM judge.

Stack: FastAPI · LangGraph · sentence-transformers (bge-small) · FAISS · rank-bm25 · PyMuPDF · Groq/Cerebras · Prometheus · Langfuse.

```bash
curl -s localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question": "How often should people with diabetes be rescreened for retinopathy?"}'
```

```json
{
  "answer": {
    "answer": "People with diabetes should have a dilated, comprehensive eye examination at least once a year if they already have retinopathy [2]. After one or more normal eye examinations, the interval can be extended ...",
    "citations": [{"context_index": 2, "source_title": "Guiding-Principles", "page_number": 8, "section": "..."}],
    "grounded": true
  },
  "latency_ms": 2252
}
```

## Contents

- [Demo](#demo)
- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Evaluation](#evaluation)
- [Results](#results)
- [Latency](#latency)
- [Design trade-offs](#design-trade-offs)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Troubleshooting](#troubleshooting)
- [Repository layout](#repository-layout)
- [Corpus and licence](#corpus-and-licence)

## Demo

```bash
python -m app.cli ingest                                   # build the index (once)
LLM_CACHE_DIR=data/llm-cache uvicorn app.main:app --port 8000 --no-access-log
# open http://localhost:8000
```

**Ask.** The answer cites passages as `[n]`; hover a marker to find the passage, click it to open the source. The bar shows where the time went per stage, and you can switch the retrieval mode per question. Questions the documents can't answer are refused.

![Answer with citations, retrieved passages and stage timings](docs/images/demo-answer.png)

**Check the citation.** The original PDF page is rendered with the cited passage highlighted.

![Source viewer with the cited passage highlighted on the PDF page](docs/images/demo-source-viewer.png)

**Compare retrievers.** One question goes through BM25, dense, hybrid, hybrid + rerank and parent-child, side by side. This view is retrieval only: no LLM call and no quota. Hovering a passage marks the same chunk in every column.

![Five retrieval configurations side by side](docs/images/demo-compare.png)

**Evaluation and System.** These tabs show the ablation, the bootstrap confidence intervals and recall against cost, then live health and Prometheus metrics.

![Evaluation view](docs/images/demo-evaluation.png)

The UI is static HTML, CSS and JS served by the API (`app/web/`), with no build step. Everything it shows comes from public endpoints:
- `POST /query` (with `mode`);
- `POST /search`;
- `GET /modes`;
- `GET /documents` and `GET /documents/{id}/pages/{n}.png?highlight=…`;
- `GET /eval/summary`;
- `/health` and `/metrics`.

`LLM_CACHE_DIR` caches answers on disk, so a repeated demo question is instant and uses no quota. The UI marks cached answers as such.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion · python -m app.cli ingest"]
        PDF[(PDFs<br/>data/raw)] --> HASH{SHA-256<br/>changed?}
        HASH -- no --> REUSE[reuse chunks +<br/>stored embeddings]
        HASH -- yes --> LOAD[Layout-aware load<br/>headings, drop running<br/>headers/footers]
        LOAD --> CLEAN[Clean + section spans]
        CLEAN --> CHUNK[Section-aware chunker<br/>children 256 tok ⊂ parents ~1024<br/>skip TOC + back matter]
        CHUNK --> EMB[Batch embed<br/>title &gt; section + text]
        EMB --> IDX
        REUSE --> IDX[(Index version<br/>FAISS · BM25 · chunks · parents<br/>CURRENT pointer)]
    end

    subgraph Query["Query · POST /query"]
        Q[Question] --> E[Embed query]
        Q --> B[BM25]
        E --> D[FAISS<br/>exact IP]
        B --> RRF[RRF fusion<br/>top 30]
        D --> RRF
        RRF --> RR[Cross-encoder<br/>rerank → top 5]
        RR -. optional .-> PC[Parent expansion<br/>→ top 3 parents]
        RR --> G[LLM<br/>grounded prompt]
        PC -.-> G
        G --> CIT[Parse citations<br/>map n → page]
        CIT --> A[Answer + citations]
    end

    IDX --> B
    IDX --> D
```

The query path is a two-node LangGraph workflow (`search` → `generate`). Every component sits behind an abstract base class (`BaseRetriever`, `BaseReranker`, `BaseChunker`, `BaseLLM`, `Tracer`) and is wired in [app/bootstrap.py](app/bootstrap.py). The eval harness can therefore swap a single stage and measure the difference.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant API as FastAPI
    participant S as SearchService
    participant L as LLM (Groq)
    C->>API: POST /query {question}
    Note over API: X-Request-ID → logs, trace
    API->>S: search(question)
    S->>S: embed · BM25 · FAISS · RRF (≈50 ms)
    S->>S: cross-encoder rerank 30 → 5 (≈1.1 s CPU)
    S-->>API: 5 contexts [1]..[5]
    API->>L: prompt: answer only from contexts, cite [n]
    alt quota exhausted (Retry-After > 120 s)
        L-->>API: 429
        API-->>C: 503 + Retry-After
    else
        L-->>API: answer with [n] markers (≈1.1 s)
        API->>API: keep only valid citations, map to page/section
        API-->>C: answer, citations, grounded, latency_ms
    end
```

### Index lifecycle

Each ingest writes a new, immutable index version; a `CURRENT` file points at the live one ([ADR 0005](docs/adr/0005-versioned-incremental-index.md)).

```mermaid
flowchart LR
    V1[v 20261215T…] --> V2[v 20261216T…]
    V2 --> V3[v 20261216T… new]
    CUR([CURRENT]) -->|atomic os.replace| V3
    CUR -.->|index rollback| V2
```

Unchanged PDFs reuse their chunks and embeddings, renamed PDFs are recognised by hash, and duplicates are ingested once. Changing the chunker or embedding model forces a full rebuild.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
cp .env.example .env              # set LLM_PROVIDER + GROQ_API_KEY (or CEREBRAS_API_KEY); both have free tiers

python -m app.cli ingest          # build/update the index from data/raw
uvicorn app.main:app --port 8000 --no-access-log
```

| Command | What |
|---|---|
| `python -m app.cli ingest [--full]` | Incremental (or full) index update |
| `python -m app.cli index list` | Versions, with `*` on the live one |
| `python -m app.cli index rollback [version]` | Repoint `CURRENT` (default: the previous version) |
| `GET /health` | Readiness, live index version, chunk count, models |
| `GET /` | Demo UI |
| `POST /query` | `{question, mode?, top_k?, include_sources?}` → answer, citations, retrieved chunks, stage timings |
| `POST /search` | `{question, mode?, top_k?}` → ranked passages, retrieval only (no LLM) |
| `GET /modes` | Retrieval modes: `bm25`, `dense`, `hybrid`, `hybrid_rerank`, `hybrid_rerank_parent` |
| `GET /documents`, `GET /documents/{id}/pages/{n}.png` | Indexed documents; a page rendered with `?highlight=` text marked |
| `GET /metrics` | Prometheus metrics |
| `docker compose up --build` | API + Prometheus + Grafana dashboard |

Tests: `pytest` runs the 530+ unit tests offline. `pytest -m integration` runs the ones that need model downloads or the network.

Configuration is in `.env` ([.env.example](.env.example) documents every setting). The main switches:
- `CHUNKER`: `section` or `recursive`;
- `PARENT_CHILD_RETRIEVAL`;
- `TOP_K` and `FINAL_TOP_K`;
- `RERANKER_MODEL`;
- `LOG_FORMAT`;
- `LANGFUSE_*` (tracing turns on when the keys are set).

Observability (request IDs, JSON logs with PII redaction, metrics, traces) is described in [docs/observability.md](docs/observability.md).

## Evaluation

Full methodology: [eval/README.md](eval/README.md). In short:

- **Dataset.** About 150 questions generated from the corpus by one LLM, filtered automatically, then reviewed by a person. The types are factual, paraphrased, multi-hop, numeric, follow-up and unanswerable. A stratified 20% is frozen as a held-out split.
- **Funnel** for the first generation run:

  | Stage | Count | Detail |
  |---|---:|---|
  | Planned and generated | 195 | |
  | Kept | 149 | |
  | Rejected: answerable without the documents | 26 | a model got them right closed-book, so they test general knowledge, not retrieval |
  | Rejected: quote checks | 16 | quote not on the cited page (5), too short (5), question copies the source (6) |
  | Rejected: other | 4 | near-duplicate (3), "unanswerable" that was answerable after all (1) |

- **Labels are verbatim quotes** (`doc`, `page`, `text`), not chunk IDs. Relevance is recomputed against each index by 5-gram coverage of at least 60%, so one dataset grades every chunking variant ([ADR 0002](docs/adr/0002-quote-based-evidence-labels.md)).
- **Retrieval metrics:** recall, precision, MRR, nDCG and hit rate at k ∈ {1, 3, 5, 10}, overall and per question type. `Tokens@k` gives the context cost of each configuration.
- **Generation metrics:** faithfulness and groundedness (claim level), answer relevance, correctness, citation precision and recall, refusal accuracy and false-refusal rate. They come from one judge call per answer to a different, larger model, at temperature 0 with a hashed prompt ([ADR 0003](docs/adr/0003-single-call-llm-judge.md)).
- **Judge validation:** a person labels 20 judged answers blind to the judge's verdicts, and the report gives agreement and Cohen's κ.
- **Reproducibility:** every run records the git SHA (and whether the tree was dirty), the dataset SHA-256, the models, the prompt hash and per-example records. LLM calls are cached on disk, so a run interrupted by a quota resumes for free. `--fail-under metric=value` turns a run into a CI gate.

## Results

<!-- RESULTS:START -->
> **Provisional.** These numbers come from the 149 generated candidates, which have not been human-reviewed yet: 124 answerable questions, retrieval only. Final numbers will come from the reviewed set and its held-out split. One question moves recall by about 0.008, so differences under about 0.05 are within noise. The paired bootstrap below says which ones are real. Raw runs, the script and the full tables are in [eval/results/provisional/](eval/results/provisional/SUMMARY.md).

**Chunking ablation:** recall@5 by retrieval config. One change per row.

| Variant | Chunks | bm25 | dense | hybrid | hybrid + rerank | + parent-child |
|---|---:|---:|---:|---:|---:|---:|
| Original pipeline (baseline) | 508 | 0.585 | 0.714 | 0.669 | **0.722** | – |
| A · plain text, fixed 256-token windows | 508 | 0.585 | 0.714 | 0.669 | 0.722 | – |
| B · layout-aware loading, fixed windows | 491 | 0.589 | 0.694 | 0.681 | 0.710 | – |
| C · section-aware chunks | 401 | 0.552 | 0.690 | 0.685 | 0.694 | 0.750 |
| D · C + contextual headers | 401 | 0.556 | 0.714 | 0.734 | 0.690 | 0.738 |
| E · D + new BM25 tokenizer | 401 | **0.657** | 0.714 | 0.730 | 0.698 | **0.750** |

Variant A runs the refactored ingestion code configured like the original pipeline. It reproduces the baseline numbers exactly, which confirms the refactor changed nothing it shouldn't.

**Which differences are real** (paired bootstrap over questions, 10,000 resamples):

| Change | Δ recall@5 | 95% CI |
|---|---:|---|
| New BM25 tokenizer (BM25 alone) | **+0.101** | [+0.032, +0.173] |
| Parent-child vs reranked chunks | **+0.048** | [+0.016, +0.085] |
| Contextual headers (hybrid) | +0.048 | [+0.000, +0.097] |
| Section chunks vs fixed windows (hybrid) | +0.004 | [−0.048, +0.056] |
| Reranking vs hybrid (section chunks) | −0.044 | [−0.101, +0.012] |
| New BM25 tokenizer (hybrid) | −0.004 | [−0.056, +0.048] |

What this says:

- **Section-aware chunking is an efficiency win, not a recall win.** It matches fixed windows on recall with 21% fewer chunks and about 7% fewer context tokens at k = 5. It also removes the tables of contents and reference lists that otherwise reach the LLM.
- **Contextual headers help the retrievers that see them.** Dense goes from 0.690 to 0.714 and hybrid from 0.685 to 0.734. The hybrid gain is borderline significant.
- **Parent-child gives the best recall** (0.750, recall@10 0.851–0.863), but it sends about 3× the context to the LLM: 3,100 vs 1,000 tokens at k = 5 (three ~1k-token parents instead of five 256-token chunks). It stays a toggle until the generation eval shows the extra context improves answers.
- **The BM25 fix helps BM25 a lot, the hybrid not at all.** On these questions dense search carries the fusion. The fix still matters: with the old tokenizer, adding BM25 to dense search made the baseline worse (0.714 → 0.669).
- **The reranker does not earn its cost here.** The MS MARCO MiniLM cross-encoder slightly improves MRR but not recall@5, and it costs about 1.4 s per query on CPU. It scores the chunk text without the contextual header. Next steps: rerank on header + text and try a biomedical or larger reranker. See [ADR 0001](docs/adr/0001-hybrid-retrieval-rrf-rerank.md).
- **By question type,** multi-hop is the weakest category for every config (about 0.5–0.56): a single top-5 search rarely brings back evidence from two different pages. Paraphrased questions are where dense beats BM25 most (0.79 vs 0.33).

Generation metrics (faithfulness, citation precision and recall, refusal accuracy) need the reviewed dataset and about two days of free-tier quota. They will be added with the final run.
<!-- RESULTS:END -->

## Latency

From one local `/query` on a CPU-only laptop (WSL2), production config (hybrid + rerank, top 5), Groq `openai/gpt-oss-20b`:

| Stage | Time |
|---|---:|
| embed query (bge-small) | 48 ms |
| BM25 | 2.4 ms |
| FAISS (exact, 401 vectors) | 0.4 ms |
| RRF | 0.3 ms |
| **cross-encoder rerank (30 pairs)** | **1,124 ms** |
| **LLM** (1,330 prompt / 271 completion tokens) | **1,072 ms** |
| end to end | 2,252 ms |

Retrieval before reranking costs about 50 ms. The cross-encoder on CPU costs as much as the LLM call. Ways to cut it, in order of effort:
1. rerank fewer candidates (`TOP_K`);
2. use a smaller cross-encoder;
3. use a GPU, or cache query embeddings and rerank scores.

Production p50/p95 per stage comes from `medsearch_stage_duration_seconds` (Grafana dashboard included). Eval runs report p50 and p95 per stage over the whole question set.

## Design trade-offs

| Decision | Chose | Over | Because | ADR |
|---|---|---|---|---|
| Fusion | RRF over BM25 + dense | weighted score fusion | no score calibration; BM25 and cosine scales differ | [0001](docs/adr/0001-hybrid-retrieval-rrf-rerank.md) |
| Second stage | cross-encoder rerank | LLM rerank | one LLM call per query is the free-tier budget | [0001](docs/adr/0001-hybrid-retrieval-rrf-rerank.md) |
| Eval labels | verbatim quotes | chunk IDs | survive re-chunking, so the chunker ablation is fair | [0002](docs/adr/0002-quote-based-evidence-labels.md) |
| Judge | one combined call, validated by κ | one call per metric | 100 requests/day/model; the cost of combining is measured | [0003](docs/adr/0003-single-call-llm-judge.md) |
| Chunking | section-aware with contextual headers | fixed windows | no cross-section chunks, no TOC/reference noise, findable context | [0004](docs/adr/0004-section-aware-chunking-parent-child.md) |
| Parent-child | toggle, off by default | always on | about 4× context per hit; adopt only if the eval says so | [0004](docs/adr/0004-section-aware-chunking-parent-child.md) |
| Index storage | immutable versions + `CURRENT` | in-place rebuild / vector DB | atomic switch, rollback, incremental by hash; no extra service at this scale | [0005](docs/adr/0005-versioned-incremental-index.md) |
| LLM client | own thin layer: limiter, retry, cache | LangChain / LiteLLM | quota-aware stop and resume, output-token budget | [0006](docs/adr/0006-llm-provider-layer.md) |
| Tracing | `Tracer` interface, no-op default | SDK decorators everywhere | runs and tests with no keys; backend swappable | [0007](docs/adr/0007-observability-tracer-interface.md) |

## Limitations

- **Small corpus.** Three PDFs: *Guiding Principles for the Care of People with or at Risk for Diabetes*, the National Diabetes Survey (NNDS) 2016 report, and an obesity review article (Annals of Neurosciences, 2021). Absolute scores won't transfer; comparisons between configurations on the same set are the point.
- **Dataset size and origin.** About 150 LLM-written questions are cleaner and more literal than real user questions. At this size, differences of a few points are within noise, and per-type rows with n < 10 are anecdotes.
- **Survey appendix in the index.** The NNDS questionnaire appendix (pages 60–94) is indexed as content and produced about 23% of the generated candidates. Most of those are low-value and get rejected in review; skipping appendix questionnaires at ingest is an open item.
- **Reranker value is unproven here.** On the provisional set, the MS MARCO MiniLM cross-encoder does not beat plain hybrid on recall@5, and it costs about 1.4 s per query on CPU (see [Results](#results)).
- **No conversation memory.** Follow-up questions are answered without their history, and the follow-up category measures that gap.
- **PDF types.** Heading detection is heuristic and tuned on these documents. Scanned PDFs (OCR) and two-column layouts are not handled.
- **Not a medical device.** Answers restate the indexed documents with citations. The system does not give clinical advice, and its refusal behaviour is measured, not guaranteed.
- **Single process.** The rate limiter, metrics and the loaded index are per process. A rollback applies on restart.

## Roadmap

- **Review the question set.** Human review of the 149 candidates (`python -m eval.review`), then freeze the held-out split.
- **Validate the judge.** 20 blind human labels, Cohen's κ against the judge.
- **Generation eval.** Faithfulness, citation precision and recall, and refusal accuracy on the reviewed set, including the held-out numbers.
- **Decide on parent-child.** Make it the default only if the extra context improves the generation metrics, not just recall.
- **Make the reranker earn its cost.** Rerank on header + text and try a biomedical or larger cross-encoder; otherwise drop it.
- **Multi-hop and follow-ups.** Query decomposition for multi-hop questions and conversation memory for follow-ups, the two weakest categories.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'app'` | uvicorn started outside the repo root | `cd` into the repo before `uvicorn app.main:app` |
| `/health` says `degraded`, `EmbeddingError: Failed to load embedding model`; log shows `401 Unauthorized` from huggingface.co | an expired Hugging Face token is cached; the Hub rejects it even for public models | `hf auth logout`, or run with `HF_HUB_OFFLINE=1` once the models are downloaded |
| `/query` returns 503 with `Retry-After` | the LLM provider's free-tier quota is exhausted | wait, or set `LLM_CACHE_DIR` so repeated questions use no quota |
| `/query` returns 503 right after start | no index yet | `python -m app.cli ingest` |
| `address already in use` on port 8000 | another server is running | stop it, or pass `--port 8001` |

## Repository layout

```
app/
  api/            FastAPI routes: /health, /query, /search, /modes, /documents, /eval/summary
  bootstrap.py    builds the object graph from settings
  chunking/       recursive and section-aware chunkers
  cli.py          ingest, index list/rollback
  core/           logging setup, timed() stage marker
  embeddings/     sentence-transformers embedder (batched)
  evaluation/     metrics, judge, runner, dataset generation and review
  graph/          LangGraph workflow (search → generate)
  indexing/       versioned IndexStore
  ingestion/      PDF loaders (plain, layout-aware), cleaner, parser
  llm/            provider clients, rate limiter, retry, cache
  observability/  request IDs, JSON logs + redaction, metrics, tracing
  retrieval/      BM25, FAISS, hybrid + RRF, rerankers, parent expansion
  services/       ingestion, indexing, search, generation, query, documents
  web/            demo UI (static HTML/CSS/JS, served at /)
eval/             dataset generation, review, run_eval, judge validation
docs/             observability guide, ADRs
deploy/           Prometheus config, Grafana dashboard
tests/            unit tests (integration tests marked)
```

## Corpus and licence

The three PDFs in `data/raw/` are included unmodified so the index, the eval set and the demo reproduce from a clean clone. Sources and licences are in [data/raw/SOURCES.md](data/raw/SOURCES.md): two NIDDK reports (U.S. government works) and one CC BY-NC 4.0 journal article. They are used for non-commercial research and demonstration only.
