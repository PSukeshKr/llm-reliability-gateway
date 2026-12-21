# ADR-004: SQLite Default + Optional Redis Rate Limiter & Exact Cache

- **Status:** Accepted
- **Date:** 2026-12-21

## Context
The gateway needs durable traces, a persistent exact cache, and token-bucket rate limiting while remaining runnable locally in 3 commands with zero mandatory external services.

## Decision
- **Trace store:** Always SQLite in WAL mode (single-file, zero-setup, fast concurrent reads).
- **Exact cache & rate limiter:** Default to in-process token bucket + SQLite exact cache for single-node local runs; automatically switch to Redis (atomic Lua token-bucket script + `SETEX` cache) when `REDIS_URL` is configured (as in `docker-compose.yml`).

## Consequences
- Single-instance overhead stays very low (~1-3 ms) and `pytest` runs without mocking Redis.
- Multi-replica deployments share rate-limit quotas and exact cache hits via Redis; semantic cache stays process-local in `v0.1.0` (documented limitation).
