# Changelog

All notable changes to this project will be documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-21

### Added
- Pluggable dense embedding backend `FastEmbedder` (`BAAI/bge-small-en-v1.5` via optional `.[dense]` extra) and `create_embedder` factory wired into `Settings` (`SEMANTIC_EMBEDDER_BACKEND`, `SEMANTIC_EMBEDDER_MODEL`).
- `eval/run_eval.py --embedder-compare` comparing `LocalHybridEmbedder` vs `FastEmbedder` on 48 pairs (including 5 distant synonym paraphrases), saved to `eval/embedder_comparison.json`.
- `eval/bench_linux.py` benchmarking Linux `asyncio` w1 vs `uvloop` w1 vs `uvloop` w4 across `c=1, 10, 25`, saved to `eval/linux_bench.json`.

### Fixed
- **Performance (`sniffio`):** Added `sniffio>=1.3.1` to runtime dependencies after `cProfile` caught `httpcore 1.0.9` spending 77% of request time in `posix.stat` via failed `import sniffio` calls on every async lock/pool operation (Linux `c=10` throughput jumped `81.9 -> 393.1` RPS; Windows `c=10` added p50 dropped `40.69 -> 1.78` ms).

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
