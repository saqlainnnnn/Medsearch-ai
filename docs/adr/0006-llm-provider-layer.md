# 0006. Provider-agnostic LLM layer with rate limiting, retries and a disk cache

- Status: Accepted
- Date: 2026-12-15

## Context

The project runs on free tiers. Groq allows about 100 requests per day per model, 8k tokens per minute, and for some models 1k output tokens per minute. Cerebras is an alternative. The original client had no retry, no rate limiting, and treated every error the same way. A long dataset-generation job crashed on a single "request too large" response, after retrying it three times and wasting quota.

## Decision

- **`BaseLLM`** returns an `LLMResponse` (text, model, prompt and completion tokens, latency, cached). Providers (`GroqLLM`, `CerebrasLLM`) subclass `RetryingChatLLM` and are chosen by `LLM_PROVIDER`; only the selected SDK is imported.
- **A client-side sliding-window rate limiter** budgets requests, total tokens and output tokens per minute. It reserves tokens before a call and settles to the real usage after it.
- **Retry only transient errors** (timeouts, connection errors, 408/409/429, 5xx), with jittered exponential backoff that honours `Retry-After`.
- **Fail fast on non-transient errors.**
  - A 429 whose `Retry-After` exceeds 120 s is a quota and raises `LLMQuotaExceededError`. The API answers 503 with `Retry-After`; batch jobs stop and can be resumed.
  - "Request too large" is permanent and is not retried.
- **`CachedLLM`** keys a disk cache on (model, parameters, prompt), so eval and dataset jobs resume for free.
- **Decorators compose:** `ObservedLLM(CachedLLM(GroqLLM(...)))`. Providers know nothing about caching or tracing.

## Consequences

- Batch jobs survive daily quotas: rerun the same command the next day.
- The rate limiter is per process. Several processes sharing one key need a shared limiter (Redis) or must rely on the provider's 429s.
- The cache makes eval numbers reproducible for a fixed prompt and model, but it also hides provider drift. Clear it to measure the live model.

## Alternatives considered

- **LangChain / LiteLLM clients.** They add retries and multi-provider support, but not quota-aware stop and resume or output-token budgeting, and they bring large dependency trees.
- **Server-side caching** (provider prompt caching). Cuts cost but not request count, which is the binding free-tier limit.
