# Architecture Decision Records

Each record covers one decision that shapes the system: the context, the decision, what it costs, and what was rejected. Records are immutable once accepted. A changed decision gets a new record that supersedes the old one.

| # | Decision | Status |
|---|---|---|
| [0001](0001-hybrid-retrieval-rrf-rerank.md) | Hybrid BM25 + dense retrieval, fused with RRF, then cross-encoder reranking | Accepted |
| [0002](0002-quote-based-evidence-labels.md) | Label eval evidence with quotes, not chunk IDs | Accepted |
| [0003](0003-single-call-llm-judge.md) | One combined LLM-judge call per answer, validated against human labels | Accepted |
| [0004](0004-section-aware-chunking-parent-child.md) | Section-aware chunking with contextual headers; parent-child retrieval as a measured toggle | Accepted |
| [0005](0005-versioned-incremental-index.md) | Immutable, versioned index directories with a CURRENT pointer; incremental updates by content hash | Accepted |
| [0006](0006-llm-provider-layer.md) | Provider-agnostic LLM layer with client-side rate limiting, retries and a disk cache | Accepted |
| [0007](0007-observability-tracer-interface.md) | Tracing behind a `Tracer` interface, no-op by default; one marker feeds metrics, traces and eval latency | Accepted |

Template: [template.md](template.md).
