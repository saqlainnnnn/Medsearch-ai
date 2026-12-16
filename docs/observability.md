# Observability

MedSearch AI has three signals:

| Signal | Answers | Where |
|---|---|---|
| Structured logs | What happened to this request? | stdout, JSON lines |
| Prometheus metrics | Is the service healthy and fast, what does it cost? | `GET /metrics` |
| Langfuse traces | Why did this answer come out this way? | Langfuse UI (optional) |

All three are tied together by the request ID. Everything is on by default except tracing, which needs keys. With no keys, the tracer is a no-op.

## Quick start

```bash
docker compose up --build          # API :8000, Prometheus :9090, Grafana :3000
# or: API on the host, monitoring in Docker
uvicorn app.main:app --port 8000 --no-access-log
docker compose up prometheus grafana
```

Grafana opens anonymously on http://localhost:3000. The **MedSearch AI** dashboard is provisioned from `deploy/grafana/dashboards/medsearch.json`.

To turn on tracing, create a project on [Langfuse Cloud](https://cloud.langfuse.com) (the free Hobby tier is enough) and set:

```bash
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com   # or https://us.cloud.langfuse.com, or your own
```

To self-host Langfuse, use [its own compose file](https://langfuse.com/self-hosting). It needs Postgres, ClickHouse, Redis and S3-compatible storage, so it is not duplicated here.

## Request IDs

Every request gets an ID:
- If the caller's `X-Request-ID` is a short ID (up to 64 characters, `[A-Za-z0-9._:-]`), it is kept, so a gateway's ID follows the request.
- Otherwise a random 32-character hex ID is generated.

The ID is:
- returned in the `X-Request-ID` response header;
- in every log line written while the request is handled, including library logs from the worker thread (for example httpx's line for the LLM call);
- in the request's trace metadata.

It is stored in a `ContextVar` (`app/observability/context.py`). FastAPI runs the sync `/query` endpoint in a threadpool that copies the context, so nothing passes the ID around by hand.

## Logs

`LOG_FORMAT=json` (the default for the API) writes one object per line:

```json
{"ts": "2026-12-16T02:39:39.942+00:00", "level": "INFO", "logger": "app.main",
 "message": "POST /query 200 2255.6ms", "request_id": "smoke-1",
 "method": "POST", "route": "/query", "status": 200, "duration_ms": 2255.6}
```

Fields passed with `logger.info(..., extra={...})` become top-level keys. CLIs (`app.cli`, `eval/*`) default to `LOG_FORMAT=text`. Run uvicorn with `--no-access-log`: the app logs every request itself, with the request ID and route.

### PII redaction

Questions are free text, and users paste identifiers into them. A filter on the log handler redacts:
- the rendered message, so values passed as `%s` arguments are caught;
- the `extra` fields;
- exception text.

The same redactor masks trace inputs and outputs before export. It replaces these with typed placeholders:

| Pattern | Placeholder |
|---|---|
| email | `[EMAIL]` |
| phone number (with separators) | `[PHONE]` |
| US SSN | `[SSN]` |
| card number (Luhn-checked) | `[CARD]` |
| labelled record number (`MRN: …`, `patient id …`) | `[MRN]` |
| labelled date of birth (`DOB …`, `born on …`) | `[DOB]` |
| IPv4 address | `[IP]` |

Limits:
- Redaction is pattern-based. It catches structured identifiers, not names or descriptive text ("my 54-year-old mother in Leeds").
- It lowers exposure; it is not a PHI compliance control.
- Questions are never logged in full by the app.
- For stricter settings, `TRACE_CONTENT=false` sends traces with timings, token usage and metadata only, with no question, prompt or answer text.

Tests (`tests/observability/test_redaction.py`) check both directions:
- the identifiers above are replaced;
- ordinary log content is left alone: durations, index versions such as `20261216T013300-9573f0`, dosages, page ranges and non-birth dates.

## Metrics

`GET /metrics` serves Prometheus text format (`METRICS_ENABLED=false` turns it off).

| Metric | Type | Labels | Use |
|---|---|---|---|
| `medsearch_http_requests_total` | counter | method, route, status | traffic, error rate |
| `medsearch_http_request_duration_seconds` | histogram | method, route | p50/p95 latency |
| `medsearch_stage_duration_seconds` | histogram | stage | where time goes: embed_query, bm25, dense, rrf, rerank, llm |
| `medsearch_llm_requests_total` | counter | model, outcome (ok/error/quota), cached | provider health, rate-limit pressure |
| `medsearch_llm_tokens_total` | counter | model, kind (prompt/completion) | cost; cached responses excluded |
| `medsearch_answers_total` | counter | grounded | share of answers that cite nothing (refusals or ungrounded) |
| `medsearch_index_info` | gauge | version, embedding_model, chunker | which index is live (after rollback, for example) |
| `medsearch_index_chunks`, `medsearch_index_documents` | gauge | none | index size |

Label values never contain user input:
- `route` is the matched path template, and anything unmatched is `"unmatched"`. A request to `/no/such/path?email=…` creates no new series.
- Stages are fixed names in code.
- Models come from config.

A single `with timed("rerank"):` marker in the code feeds three consumers:
1. the stage histogram;
2. the eval runner's per-stage latency;
3. a trace span.

Instrumenting a new stage is therefore one line (`app/core/timing.py`).

Useful queries:

```promql
# p95 /query latency
histogram_quantile(0.95, sum by (le) (rate(medsearch_http_request_duration_seconds_bucket{route="/query"}[5m])))
# p95 per stage
histogram_quantile(0.95, sum by (le, stage) (rate(medsearch_stage_duration_seconds_bucket[5m])))
# tokens per minute
sum by (kind) (rate(medsearch_llm_tokens_total[5m])) * 60
# share of answers citing nothing
sum(rate(medsearch_answers_total{grounded="false"}[15m])) / sum(rate(medsearch_answers_total[15m]))
```

From one local `/query` on CPU:
- rerank took 1.12 s and the LLM 1.07 s;
- query embedding took 48 ms, BM25 2.4 ms, dense search 0.4 ms and RRF 0.3 ms.

The cross-encoder dominates as much as the LLM does. That is the case for a GPU, a smaller reranker, or fewer candidates.

**Limitation:** counters live in-process. With several uvicorn workers, each one exposes its own values and Prometheus scrapes whichever worker answers. Run one worker per container (as the Dockerfile does) and scale with containers, or switch prometheus_client to multiprocess mode.

## Traces

With Langfuse keys set, each `/query` is one trace:

```
query  (chain; input: question, top_k; tags: api; metadata: request_id, index_version)
├── search          (retriever; output: chunk ids, sources, pages, scores)
│   ├── embed_query
│   ├── dense / bm25 / rrf
│   └── rerank
└── generate        (metadata: grounded, cited context numbers)
    └── llm
        └── llm.completion  (generation: model, prompt, answer, token usage)
```

Design choices:

- **Interface first.** Services depend on `Tracer` (`app/observability/tracing.py`):
  - `NoopTracer` is used without keys;
  - `LangfuseTracer` adapts the Langfuse v5 SDK, which is built on OpenTelemetry;
  - the SDK is imported only when keys are set;
  - a client that fails to initialise degrades to no-op with a warning.
- **One tracer per process.** It is installed at app startup and at the start of an eval run, like OpenTelemetry's global provider. Stage timers deep in retrieval code look it up, so it is not threaded through every constructor.
- **Spans only inside a trace.** Ingestion and the CLI also run timed stages; outside a trace those record nothing, so there are no stray one-span traces.
- **LLM calls are a decorator.** `ObservedLLM` wraps any `BaseLLM`, as `CachedLLM` does, so providers know nothing about tracing.
- **Failures are recorded and re-raised.** A failed span is marked `ERROR` with the exception message. Tracing errors (flush, scores) are logged and never reach the caller.

## Eval runs as traces

`python -m eval.run_eval` installs the tracer too. Every example becomes a trace:

| | Retrieval | Generation |
|---|---|---|
| Name | `eval.retrieval` | `eval.generation` |
| Tags | `eval`, `run:<run_id>`, `retrieval`, `config:<name>` | `eval`, `run:<run_id>`, `generation`, `config:<name>` |
| Scores | `recall@k`, `precision@k`, `mrr@k`, `hit_rate@k`, `ndcg@k` at the largest k | `faithfulness`, `groundedness`, `relevance`, `correctness`, `citation_precision`, `citation_recall`, `is_refusal` |
| Nested spans | stages | stages, plus the SUT and judge LLM calls (`sut`, `judge`) |

In Langfuse:
- filter by tag `run:<id>` to see one run;
- filter by `config:hybrid_rerank` and score to find the worst examples of a configuration;
- open a trace to see exactly which chunks it retrieved, what was sent to the model and how the judge scored it.

The run's JSON in `eval/results/` records `tracing.enabled` and the tags, so a result file can be matched to its traces.

Usage cost: a retrieval trace is about 6 observations and a generation trace about 12, plus scores. One full run (150 questions × 5 configs plus generation, counting scores) is roughly 10k Langfuse units, which fits the free tier's monthly allowance a few times over. Use `--limit` for smoke runs.

## Files

| Path | What |
|---|---|
| `app/observability/context.py` | request ID ContextVar |
| `app/observability/redaction.py` | PII patterns |
| `app/observability/logging.py` | JSON/text formatters, request-ID and redaction filters |
| `app/observability/metrics.py` | `Metrics` (own registry; one default instance served by the app) |
| `app/observability/tracing.py` | `Tracer`, `NoopTracer`, `LangfuseTracer`, `build_tracer` |
| `app/observability/llm.py` | `ObservedLLM` decorator |
| `app/core/timing.py` | `timed()` stage marker: recorder, listeners, spans |
| `docker-compose.yml`, `deploy/` | Prometheus scrape config, Grafana datasource and dashboard |
