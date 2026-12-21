# ADR-002: Explicitly Scope Out SSE Streaming (`stream: true`)

- **Status:** Accepted
- **Date:** 2026-12-21

## Context
Production chat UIs rely heavily on Server-Sent Events (`stream: true`) for lower time-to-first-token (TTFT).

## Decision
Reject `stream: true` requests with HTTP `400` and error code `streaming_not_supported` in `v0.1.0`.

## Rationale
Three core features of this gateway fundamentally conflict with token-by-token streaming:
- **Strict schema validation & bounded repair:** Once malformed tokens are flushed to the client, the gateway cannot retract them and trigger a repair retry.
- **Semantic & exact cache write-through:** Caching requires a complete, validated response payload.
- **Exact token/cost accounting:** Not all providers emit `usage` on the final SSE chunk without `stream_options.include_usage`.

## Alternatives Considered
- **Buffer entire stream internally:** Defeats TTFT benefits while adding SSE parsing complexity.
- **Unvalidated passthrough bypass:** Viable future extension behind an explicit `X-Gateway-Bypass-Validation: true` header, deferred to keep `v0.1.0` focused and honest.
