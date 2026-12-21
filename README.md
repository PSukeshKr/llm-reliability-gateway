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

Measured from [`eval/results.json`](eval/results.json) (Windows 11), [`eval/embedder_comparison.json`](eval/embedder_comparison.json) (WSL2 dense vs hybrid), and [`eval/linux_bench.json`](eval/linux_bench.json) (WSL2 `asyncio` vs `uvloop`). Baseline pre-fix snapshot is in [`eval/baseline_results.json`](eval/baseline_results.json).
- **Hardware:** AMD Ryzen 5 7530U (12 logical CPUs), Python `3.12.10` (Windows 11) / `3.12.16` (WSL2 Linux `6.18.33.2`), `seed=42`, mock LLM in a separate OS subprocess (`20 ms` base latency; `25 ms` mixed workload).

### 1. Proxy Overhead — Windows 11 vs Linux (`asyncio` / `uvloop` / Multi-Worker)

All configs bypass cache (`X-Gateway-Cache-Control: no-cache`) against a `20 ms` mock LLM subprocess (`n=80` Windows, `n=200` Linux):

| Platform / Config | `c=1` Added p50 / p95 | `c=10` Added p50 / p95 | `c=10` RPS | `c=25` Added p50 / p95 | `c=25` RPS |
|---|---:|---:|---:|---:|---:|
| Direct Mock (Linux `uvloop` w4) | `22.01 / 22.68 ms` | `22.13 / 24.50 ms` | `438.1` | `33.60 / 75.37 ms` | `588.4` |
| **Windows 11** (`asyncio` w1, **after `sniffio`**) | **`+0.10 / +0.35 ms`** | **`+1.78 / +32.71 ms`** | — | — | — |
| **Linux** `asyncio` w1 | **`+1.83 / +1.87 ms`** | **`+2.35 / +6.01 ms`** | **`393.1`** | `+16.05 / +116.61 ms` | **`325.6`** |
| **Linux** `uvloop` w1 | `+1.87 / +2.17 ms` | `+3.32 / +6.93 ms` | `372.8` | `+66.54 / +254.11 ms` | `186.6` |
| **Linux** `uvloop` w4 | `+1.81 / +2.15 ms` | `+4.83 / +10.96 ms` | `347.7` | `+76.67 / +306.48 ms` | `169.2` |

**Key finding:** Multi-worker (`uvloop_w4`) was *slower* than single-worker `asyncio_w1` at `c=25` (`169.2` vs `325.6` RPS) — 4 separate worker processes contend on the single SQLite WAL file lock during trace writes, and our `c=1`/`c=10` workload is dominated by JSON/Pydantic/regex work rather than epoll dispatch. (See the `sniffio` / `httpcore` postmortem entry below — fixing it cut `c=10` added p50 from **`40.69 ms` → `1.78 ms` on Windows** and jumped Linux gateway throughput **4.8×** from `81.9` → **`393.1` RPS**!)

### 2. Realistic Mixed Workload (100 Requests: Repeats, Paraphrases, Traps, Uniques)

| Config | Exact Hits | Semantic Hits | Hit Ratio | Trap False Hits | Cost (USD) | Saved | p50 | p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Uncached baseline | 0 | 0 | 0.0% | 0 / 8 | `$0.001513` | 0.0% | 33.81 ms | 42.39 ms |
| Exact cache only | 60 | 0 | 60.0% | 0 / 8 | `$0.000611` | **59.62%** | 1.86 ms | 41.00 ms |
| Exact + Semantic (raw cosine, `0.72`) | 44 | 42 | 86.0% | **8 / 8** | `$0.000212` | 86.15% | 1.75 ms | 39.06 ms |
| Exact + Semantic (**guarded**, `0.72`) | 48 | 19 | **67.0%** | **0 / 8** | `$0.000508` | **66.88%** | 1.81 ms | 40.79 ms |

**Takeaway:** Naive semantic caching looks great on hit ratio (`86%`) until you count false hits—it poisoned **100% (8/8)** of negation/number/entity/antonym traps. Adding lexical safety guards gives up hit ratio (`86% -> 67%`) to eliminate those traps on this workload while still beating exact-only by `+7.3` percentage points of cost savings.

### 3. Semantic Cache: `LocalHybridEmbedder` vs `FastEmbedder` (`BAAI/bge-small-en-v1.5`)

48 labeled pairs: `23` positives (`18` lexical/typo paraphrases + `5` distant synonym paraphrases) vs `25` hard negatives (negation, number, entity, antonym, direction flips). Measured in WSL2 Linux ([`eval/embedder_comparison.json`](eval/embedder_comparison.json)):

| Metric | `LocalHybridEmbedder` (TF-IDF) | `FastEmbedder` (`bge-small-en-v1.5` ONNX) |
|---|---:|---:|
| Embed latency (mean / p95) | **`0.038 ms / 0.052 ms`** | `6.850 ms / 7.661 ms` (**180× slower**) |
| **Guards OFF** — False-Hit Rate @ `0.85` | `36.0%` (9/25) | **`100.0%` (25/25)** |
| **Guards OFF** — False-Hit Rate @ `0.90` | `8.0%` (2/25) | **`84.0%` (21/25)** |
| **Guards OFF** — False-Hit Rate @ `0.95` | `0.0%` (0/25) | **`60.0%` (15/25)** |
| **Guards ON** — True-Hit Rate @ `0.70` | `47.8%` (11/23) | **`78.3%` (18/23)** |
| **Guards ON** — True-Hit Rate @ `0.85` | `26.1%` (6/23) | **`73.9%` (17/23)** |
| **Guards ON** — False-Hit Rate @ `0.85` | **`0.0%` (0/25)** | `8.0%` (2/25) |
| Synonym recall @ `0.65` (OFF / ON) | `0.0% / 0.0%` | `80.0% / 0.0%` (entity guard blocked acronym diffs) |

**The surprising finding:** Swapping TF-IDF for a real dense transformer embedder **made unguarded false hits dramatically worse**:
- `"Is SQLite WAL mode safe for network filesystems?"` vs `"...not safe..."` → **`0.9935`** cosine similarity!
- `"Migrate user sessions from Redis to Postgres"` vs `"...Postgres to Redis"` → **`0.9991`** cosine similarity!
- `"Convert a JSON config file to YAML format"` vs `"...YAML to JSON"` → **`0.9914`** cosine similarity!
- `"Sort the trace table in ascending latency order"` vs `"...descending..."` → **`0.9884`** cosine similarity!
- `"Use a semantic similarity threshold of 0.85"` vs `"...of 0.55"` → **`0.9833`** cosine similarity!

**No cosine threshold alone can make semantic caching safe** when direction flips score `0.9991`. The best operating point in this benchmark is **dense embeddings *paired with* lexical safety guards** (`73.9%` true-hit rate @ `0.85`, `8.0%` FHR vs `100.0%` FHR unguarded)—and for zero-cost/sub-millisecond local runs, `LocalHybridEmbedder` stays the default (`0.038 ms`, `0.0%` FHR @ `0.85` with guards).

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
| **Hidden `httpcore` hot-path `stat()` storm** | Linux `c=10` `81.9` RPS (`400 ms` p95); Win `c=10` `+40.69 ms` p50 | `cProfile` showed `77%` of CPU (`247 / 354 ms`) spent in `posix.stat` via `import sniffio` inside `httpcore 1.0.9` on every lock call when `sniffio` wasn't installed | Added `sniffio>=1.3.1` to deps -> Linux `c=10` **`393.1` RPS (`+2.35 ms` p50, 4.8× faster)**; Win `c=10` **`+1.78 ms` p50 (22.9× faster)** |

**Lesson from the `httpcore` bug:** Our first guess blamed Windows timer granularity and Python's event loop. Only running `cProfile` + comparing raw keep-alive sockets (`3,006–5,923` RPS) against `httpx.AsyncClient` (`66–180` RPS) exposed the real root cause. Upstream note: caching `sniffio` at module import time in `encode/httpcore` (just like `anyio`/`trio` already are) fixes this for everyone without requiring `sniffio`.

**What remains slow (honest finding):** Multi-worker `uvicorn --workers 4` regresses slightly at `c=25` (`169.2` RPS vs `325.6` RPS on `asyncio_w1`) because 4 processes contend on the single SQLite WAL file lock during trace writes; switching trace persistence to Postgres/ClickHouse or a dedicated log shipper solves multi-worker scaling.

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
