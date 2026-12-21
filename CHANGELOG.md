# Changelog

All notable changes to this project will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-21

### Added
- OpenAI-compatible `POST /v1/chat/completions`, `GET /v1/models`, `GET /health`, `GET /metrics`, and `GET /traces` endpoints.
- Typed `pydantic-settings` configuration with fail-fast URL and numeric validation.
- Structured JSON logging with `X-Request-ID` propagation and SQLite WAL trace persistence with background batched writer.
- Dual RPM/TPM token-bucket rate limiter (in-memory default + atomic Redis Lua script when `REDIS_URL` is configured).
- Two-tier caching: deterministic SHA-256 exact cache (SQLite/Redis) and partitioned local hybrid semantic cache with optional lexical safety guards (numbers, negations, entities, polar antonyms).
- Model router with per-target timeouts, transient retries (`429`/`5xx`/timeout), circuit breaker (`closed` -> `open` -> `half_open`), and automatic primary-to-secondary fallback.
- Strict JSON / JSON-Schema validation with zero-retry markdown fence stripping and bounded multi-turn retry-repair loop with accurate cumulative cost accounting.
- Heuristic PII redaction (email, US phone, SSN, Luhn-checked credit cards, common API key prefixes) and prompt-injection risk scoring (including zero-width stripping and padded base64 decoding).
- Deterministic controllable mock LLM server (`gateway.mock_llm`) and reproducible evaluation harness (`eval/run_eval.py`).
- Multi-stage pinned Dockerfile, `docker-compose.yml` (gateway + Redis + mock LLM), GitHub Actions CI, Dependabot, pre-commit config, and ADRs (`docs/decisions/`).
