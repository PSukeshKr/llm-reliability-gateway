# ADR-003: Zero-Dependency Local Hybrid Embedder for Semantic Caching

- **Status:** Accepted
- **Date:** 2026-12-21

## Context
Evaluating semantic-cache false-hit rates requires a deterministic, fast, zero-cost embedding function that runs identically on CI and developer laptops without GPU drivers or API spend.

## Decision
Implement a pure-Python sparse L2-normalized **hybrid word (1-2 gram) + character (3-5 gram) hashed TF embedder** behind an `Embedder` protocol, paired with optional **safety guards** (number parity, negation parity, uppercase/quoted entity parity, and partition scoping by `model`, `system` prompt hash, and `response_format` hash).

## Trade-offs
- **Pros:** Sub-millisecond latency, zero external downloads, 100% reproducible, directly exposes why naive cosine similarity fails on negation/number/entity flips.
- **Cons:** Weaker recall on distant synonym paraphrases than dense transformer embeddings (e.g., `bge-small-en-v1.5` or `text-embedding-3-small`).
- **Mitigation:** Keep the `Embedder` protocol pluggable so a dense embedder can be dropped in and benchmarked with the exact same `eval/run_eval.py` threshold sweep.
