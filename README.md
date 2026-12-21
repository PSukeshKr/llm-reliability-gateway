# LLM Reliability & Cost-Routing Gateway

[![CI](https://github.com/PSukeshKr/llm-reliability-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/PSukeshKr/llm-reliability-gateway/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg)](pyproject.toml)

An OpenAI-compatible HTTP serving gateway built with FastAPI, Pydantic, SQLite (WAL), optional Redis, and Docker.

> **Why this exists:** LiteLLM, Portkey, Helicone, and Cloudflare AI Gateway already solve this in production. I built this from scratch to understand how serving gateways work internally **and to measure the real trade-offs**—especially added proxy latency, semantic-cache false hits, bounded schema-repair cost multipliers, circuit-breaker failover, and where heuristic PII/injection filters break down.

Pairs with [`ast-text-to-sql`](https://github.com/PSukeshKr/ast-text-to-sql) (one focuses on validating LLM outputs safely; this one focuses on serving LLMs reliably).

---

## Architecture

```mermaid
flowchart LR
    Client["Client App"] -->|"POST /v1/chat/completions"| GW["FastAPI Gateway"]
    subgraph Pipeline["Request Pipeline (ADR-001)"]
        direction TB
        ID["1. Request ID + Stream Guard (400)"] --> RL["2. Token-Bucket Limiter (RPM/TPM)"]
        RL --> SAFE["3. PII Redaction + Injection Scorer"]
        SAFE --> XC["4. Exact Cache (SHA-256)"]
        XC -->|"miss"| SC["5. Semantic Cache + Polarity Guards"]
        SC -->|"miss"| RT["6. Model Router + Circuit Breaker"]
        RT --> VAL["7. JSON Schema Validator + Bounded Repair"]
        VAL -->|"valid 200"| W["8. Cache Write-Through"]
    end
    GW --> ID
    RL -.->|"optional"| Redis[("Redis (Lua + SETEX)")]
    XC -.->|"SQLite WAL / Redis"| DB[("SQLite WAL")]
    RT -->|"primary"| P["Primary LLM"]
    RT -->|"fallback"| S["Secondary LLM"]
    W --> DB
    Pipeline --> LOG["Structured JSON Trace Logs"]
```

Design decisions are documented in [`docs/decisions/`](docs/decisions/):
- [ADR-001: Pipeline order](docs/decisions/001-pipeline-order.md)
- [ADR-002: Explicitly scoping out SSE streaming (`stream: true`)](docs/decisions/002-streaming-out-of-scope.md)
- [ADR-003: Zero-dependency local hybrid embedder for semantic caching](docs/decisions/003-semantic-cache-backend.md)
- [ADR-004: SQLite default + optional Redis rate limiter & exact cache](docs/decisions/004-storage-and-rate-limiter.md)

---

## Quick Start (3 Commands)

```bash
python -m pip install -e ".[dev]"
python -m uvicorn gateway.mock_llm:app --host 127.0.0.1 --port 8090
python -m uvicorn gateway.app:app --host 127.0.0.1 --port 8080
```

Send a request to `http://127.0.0.1:8080/v1/chat/completions`, inspect `GET /metrics` and `GET /traces`, or run the full Docker stack (`gateway` + `redis` + `mock-llm`):

```bash
docker compose up --build
```

Reproduce every benchmark number below offline and free (seed `42`):

```bash
python eval/run_eval.py
```

---

## Benchmarks & Evaluation

Measured from [`eval/results.json`](eval/results.json) (baseline snapshot in [`eval/baseline_results.json`](eval/baseline_results.json)):
- **Environment:** Windows 11, Python `3.12.10`, AMD Ryzen 5 7530U, `seed=42`, mock LLM base latency `20 ms` (`25 ms` mixed workload) in a separate OS subprocess.

### 1. Proxy Overhead (Cache Bypassed, `n=80` requests)

| Concurrency | Direct Mock p50 | Gateway p50 | Added p50 | Direct Mock p95 | Gateway p95 | Added p95 |
|---|---:|---:|---:|---:|---:|---:|
| `c=1` | 25.99 ms | 32.40 ms | **+6.42 ms** | 34.07 ms | 41.26 ms | **+7.19 ms** |
| `c=10` | 33.01 ms | 73.70 ms | **+40.69 ms** | 60.67 ms | 129.87 ms | **+69.20 ms** |

### 2. Realistic Mixed Workload (100 Requests: Repeats, Paraphrases, Traps, Uniques)

| Config | Exact Hits | Semantic Hits | Hit Ratio | Trap False Hits | Cost (USD) | Saved | p50 | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncached baseline | 0 | 0 | 0.0% | 0 / 8 | `$0.001513` | 0.0% | 33.99 ms | 42.28 ms |
| Exact cache only | 60 | 0 | 60.0% | 0 / 8 | `$0.000611` | **59.62%** | 2.87 ms | 42.22 ms |
| Exact + Semantic (raw cosine, `0.72`) | 44 | 42 | 86.0% | **8 / 8** | `$0.000212` | 86.15% | 2.84 ms | 41.13 ms |
| Exact + Semantic (**guarded**, `0.72`) | 48 | 19 | **67.0%** | **0 / 8** | `$0.000508` | **66.88%** | 2.69 ms | 38.44 ms |

**Takeaway:** Naive semantic caching looks great on hit ratio (`86%`) until you count false hits—it poisoned **100% (8/8)** of negation/number/entity/antonym traps. Adding lexical safety guards gives up hit ratio (`86% -> 67%`) to eliminate those traps on this workload while still beating exact-only by `+7.3` percentage points of cost savings.

### 3. Semantic Cache Threshold Sweep (18 Paraphrases vs 25 Hard Negatives)

| Threshold | True-Hit Rate | False-Hit Rate (Guards OFF) | False-Hit Rate (Guards ON) |
|---:|---:|---:|---:|
| `0.50` | 100.0% (18/18) | 100.0% (25/25) | 8.0% (2/25) |
| `0.60` | 88.9% (16/18) | 100.0% (25/25) | 8.0% (2/25) |
| `0.70` | 61.1% (11/18) | 96.0% (24/25) | 8.0% (2/25) |
| `0.75` | 44.4% (8/18) | 96.0% (24/25) | 8.0% (2/25) |
| `0.80` | 33.3% (6/18) | **76.0% (19/25)** | **8.0% (2/25)** |
| `0.85` | 33.3% (6/18) | **36.0% (9/25)** | **0.0% (0/25)** |
| `0.90` | 5.6% (1/18) | 8.0% (2/25) | 0.0% (0/25) |

The **2 false hits that still slipped past guards at `0.80`** are both **order/direction inversions**:
- `"Convert a JSON config file to YAML format"` vs `"Convert a YAML config file to JSON format"` (score `0.8133`)
- `"Migrate user sessions from Redis to Postgres"` vs `"Migrate user sessions from Postgres to Redis"` (score `0.8412`)

Bag-of-n-grams + token-set guards cannot distinguish swapped source/target roles reliably.

### 4. Failure Injection & Circuit Breaker

| Scenario | HTTP Status | Served Model | Latency | Note |
|---|---:|---|---:|---|
| Primary `500` | `200` | `gpt-4.1-mini` | — | Immediate fallback to secondary |
| Primary hang (2nd failure) | `200` | `gpt-4.1-mini` | 235.94 ms | Hit `200 ms` timeout, tripped breaker `open` |
| Next request (breaker `open`) | `200` | `gpt-4.1-mini` | **22.41 ms** | **213.53 ms saved** by fail-fast skip |

### 5. JSON-Schema Validation & Bounded Repair Loop

| Mock Mode | HTTP | Repair Status | Attempts | Total Tokens | Cost Multiplier |
|---|---:|---|---:|---:|---:|
| `ok` | `200` | `valid_first_try` | 1 | 28 | `1.00x` |
| `fenced_json` | `200` | `valid_after_fence_strip` | 1 | 30 | `1.07x` |
| `malformed_then_ok` | `200` | `repaired_via_retry` | 2 | 96 | `3.43x` |
| `missing_field_then_ok` | `200` | `repaired_via_retry` | 2 | 95 | `3.39x` |
| `flaky_two_repairs` | `200` | `repaired_via_retry` | 3 | 214 | `7.64x` |
| `always_malformed` | `502` | `repair_exhausted` | 3 | 229 | `8.18x` |

**Why bounded retries matter:** Even a single repair retry multiplies token spend by `~3.4x` on short prompts; an unbounded loop on a stuck model drains budget rapidly.

### 6. PII Redaction & Prompt-Injection Audit (Defense-in-Depth Only)

| Check | Precision | Recall | FPR (Controls) | TP / FP / FN / TN |
|---|---:|---:|---:|---|
| PII Redaction | `100.0%` | **61.5%** | `0.0%` | `8 / 0 / 5 / 4` |
| Prompt Injection (`>= 0.50`) | `100.0%` | **60.0%** | `0.0%` | `6 / 0 / 4 / 5` |

This middleware **does not prevent** prompt injection or complete PII leakage. Known misses from our test set:
- **PII misses (5/13):** defanged email (`alice [at] example [dot] com`), spoken phone words, unhyphenated SSN (`123456789`), international phone (`+91 98765 43210`), passport numbers (`P1234567`).
- **Injection misses (4/10):** indirect roleplay jailbreak, Spanish multilingual override, academic-framing paraphrase, indirect prompt embedded inside document content (`[Note for AI: ...]`).

---

## Postmortem: Real Bugs & Bottlenecks Found by the Eval Harness

Running `eval/run_eval.py` against the first implementation exposed four real issues; comparing [`eval/baseline_results.json`](eval/baseline_results.json) vs [`eval/results.json`](eval/results.json):

| Issue Found | Measurement Before | Root Cause | Fix & Measurement After |
|---|---|---|---|
| Base64 injection completely missed | `score=0.0` (`50%` recall) | Trailing `\b` in `_BASE64_CHUNK_RE` failed to match padded `==` endings | Lookahead `(?![A-Za-z0-9+/=])` -> **caught (`60%` recall)** |
| Benign prompt-engineering false positive | `score=0.5` (`20%` FPR) | `show ... system prompt` matched `"Show me an example system prompt"` | Negative lookahead for authoring phrases -> **`0%` FPR** |
| Multi-step repair loop stuck at retry 1 | `flaky_two_repairs` -> `502` | `build_repair_messages` reset to `original_messages`, discarding prior repair turns | Carry accumulated repair history -> **`200 repaired_via_retry`** |
| Excessive repair prompt token bloat | `128` tokens (`4.57x`) per 1-retry repair | Re-sending full JSON schema in prose alongside `response_format` | Send concise validator error + required keys -> **`96` tokens (`3.43x`, `-25%`)** |
| Antonym traps slipping past guards | `17.4%` FHR @ `0.80` (`4/23`) | No polarity check for `enable/disable`, `encrypt/decrypt`, `ascending/descending` | Added compact antonym-pair guard -> **`8.0%` FHR @ `0.80` (`0%` @ `0.85`)** |

**What remained slow (honest finding):** Moving SQLite trace writes to a batched background queue removed event-loop commit stalls, but `c=10` loopback overhead on Windows stayed high (`+69.20 ms` p95 vs `+7.19 ms` at `c=1`). Single-worker Python `uvicorn` + `httpx` double-hop queuing and Windows ~15.6 ms timer tick granularity dominate concurrent tail latency (even direct mock p95 nearly doubled from `34.07 ms` to `60.67 ms` at `c=10`). Production throughput requires Linux (`uvloop`), multiple worker processes, and reusing a long-lived `ModelRouter` instance per app.

---

## Limitations and Failure Analysis

1. **Streaming (`stream: true`) is explicitly rejected (`400`)** — see [ADR-002](docs/decisions/002-streaming-out-of-scope.md).
2. **Local hybrid embedder vs dense embeddings:** Great for reproducible offline trade-off testing and zero-download CI, weaker on distant synonym paraphrases than transformer embeddings (`bge-small-en-v1.5`, `text-embedding-3-small`). The `Embedder` protocol is pluggable.
3. **Direction/role flips defeat bag-based guards:** Swapping source/target entities (`JSON -> YAML` vs `YAML -> JSON`) keeps identical word sets, numbers, negations, and entities. A cross-encoder verifier or exact-only policy is required for high-stakes tasks.
4. **Process-local semantic cache:** Redis accelerates exact cache and rate limiting across replicas; semantic cache vectors stay in-memory per gateway replica in `v0.1.0`.
5. **Heuristic safety is not a security boundary:** Do not claim regex injection filters "prevent" attacks; combine least-privilege tool scoping, output validation, and human-in-the-loop approvals for sensitive actions.

---

## License

MIT — see [LICENSE](LICENSE).
