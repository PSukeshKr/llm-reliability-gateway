# ADR-001: Gateway Request Pipeline Order

- **Status:** Accepted
- **Date:** 2026-12-21

## Context
An LLM reliability gateway combines auth, rate limiting, PII/injection checks, caching, fallback routing, schema validation/repair, and trace logging. Changing stage order affects security, cache correctness, and cost.

## Decision
Execute stages in this fixed order for `POST /v1/chat/completions`:

1. **Request ID & trace timer** (`X-Request-ID` propagated or generated UUIDv4)
2. **Request validation** (reject `stream: true` with explicit `400`, validate schema)
3. **Token-bucket rate limit** (before safety parsing and cache lookup to bound CPU/store load under abuse)
4. **Input safety middleware** (PII redaction + prompt-injection heuristic scoring)
5. **Exact response cache** (partitioned by model, `response_format`, `temperature`, `max_tokens`, and post-redaction messages)
6. **Semantic response cache** (same partition key excluding raw message text; optional lexical safety guards)
7. **Model router with circuit breaker & fallback** (`primary` -> `secondary`)
8. **Strict JSON schema validation & bounded retry-repair** (tracks raw failure, optional fence strip, and retry turns)
9. **Cache write-through** (only for `200 OK` responses that passed schema validation)
10. **Structured JSON log & SQLite trace persistence** (records total cost across retries and counterfactual `saved_cost_usd` on cache hits)

## Consequences
- Raw PII is never written to cache keys, upstream payloads, or trace logs.
- Invalid/unrepaired LLM responses never poison either cache tier.
- Rate-limited requests still emit trace records with `429` status for observability.
