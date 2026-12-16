# 0007. Tracing behind a `Tracer` interface; one stage marker feeds everything

- Status: Accepted
- Date: 2026-12-16

## Context

Three consumers want per-stage timing:
- the eval runner (latency tables);
- Prometheus (production histograms);
- a tracer (per-request waterfall).

Tracing needs a backend (Langfuse) with keys that most developers and CI do not have. The app must also run, and its tests must pass, with no observability infrastructure at all.

## Decision

- **One marker.** `with timed("rerank"):` (`app/core/timing.py`) records into:
  1. the eval recorder, when one is active;
  2. registered stage listeners, such as the Prometheus histogram;
  3. the active tracer, as a span.
- **A `Tracer` interface** with `trace()` and `span()`:
  - `NoopTracer` is the default;
  - `LangfuseTracer` adapts the Langfuse v5 SDK (OpenTelemetry based) and is built only when both keys are set. The SDK is imported lazily, and a client that fails to initialise degrades to no-op with a warning.
- **The tracer is process-wide** (`set_tracer` / `get_tracer`), like OpenTelemetry's global provider. Stage markers deep in retrieval code look it up, so it is not threaded through every constructor. Spans outside a trace record nothing: ingestion and CLI runs do not produce stray traces.
- **LLM observation is a decorator** (`ObservedLLM`): generation spans with token usage, plus Prometheus counters.
- **Content handling.** Trace inputs and outputs pass through the same PII redactor as logs. `TRACE_CONTENT=false` sends only names, timings, usage and metadata.
- **Eval examples are traces** tagged `eval`, `run:<id>` and `config:<name>`, with metrics and judge scores attached as trace scores.

## Consequences

- No keys: zero tracing cost beyond a context manager per stage. Every test runs offline. The Langfuse adapter is tested against the real SDK with an in-memory OpenTelemetry exporter.
- Process-wide state is a trade-off against dependency injection. Tests install a recording tracer through a fixture and restore the previous one.
- Prometheus counters are per process. Multi-worker deployments need one worker per container or prometheus_client's multiprocess mode.

## Alternatives considered

- **Plain OpenTelemetry with an OTLP exporter.** Vendor-neutral, but loses LLM-specific views (generations, token cost, scores, eval runs) unless rebuilt. Langfuse v5 is OpenTelemetry underneath, so moving later is cheap.
- **Langfuse `@observe` decorators throughout.** Less code, but couples every module to the SDK and makes it a hard dependency.
- **Inject the tracer everywhere.** Pure, but stage markers in retrievers and rerankers would need it in every constructor for no gain in testability.
