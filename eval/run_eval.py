"""Reproducible evaluation & benchmark suite for llm-reliability-gateway.

Starts a local mock LLM server and the gateway on ephemeral localhost ports, runs:
1. Pure proxy overhead benchmark (direct mock vs through gateway, c=1 and c=10)
2. Mixed realistic workload (cache hit ratio, latency & cost saved across 4 configs)
3. Semantic cache threshold sweep (0.50 -> 0.95, guards OFF vs guards ON)
4. Failure-injection & circuit-breaker recovery test
5. JSON-schema validation & bounded retry-repair benchmark
6. PII redaction & prompt-injection recall/FPR audit (exact catches & misses)

Writes versioned JSON report to eval/results.json.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.dataset import (  # noqa: E402
    INJECTION_AUDIT_CASES,
    PII_AUDIT_CASES,
    SEMANTIC_CACHE_PAIRS,
)

from gateway.config import Settings  # noqa: E402
from gateway.cost import estimate_cost_usd  # noqa: E402
from gateway.safety import redact_text, score_prompt_injection  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 3)


def _git_commit() -> str:
    try:
        return subprocess.check_output(  # noqa: S603
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "uncommitted"


def _cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(  # noqa: S603
                [  # noqa: S607
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor).Name",
                ],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if out:
                return out
        except (OSError, subprocess.SubprocessError):
            return platform.processor() or "unknown"
    if platform.system() == "Linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            return platform.processor() or "unknown"
    return platform.processor() or "unknown"


class _SubprocessServer:
    """Runs an ASGI app in a dedicated OS process so GIL is never shared with the gateway."""

    def __init__(self, app_target: str, port: int, env_overrides: dict[str, str]) -> None:
        self.url = f"http://127.0.0.1:{port}"
        env = os.environ.copy()
        env.update(env_overrides)
        self.proc = subprocess.Popen(  # noqa: S603
            [
                sys.executable,
                "-m",
                "uvicorn",
                app_target,
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "critical",
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def start(self) -> None:
        deadline = time.time() + 15.0
        while time.time() < deadline:
            try:
                if httpx.get(f"{self.url}/health", timeout=0.5).status_code == 200:
                    return
            except Exception:
                time.sleep(0.05)
        self.stop()
        raise RuntimeError(f"Subprocess server at {self.url} failed to start")

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class _BackgroundServer:
    def __init__(self, app: Any, port: int) -> None:
        config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="critical")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.url = f"http://127.0.0.1:{port}"

    def start(self) -> None:
        self.thread.start()
        deadline = time.time() + 10.0
        while time.time() < deadline:
            try:
                if httpx.get(f"{self.url}/health", timeout=0.5).status_code == 200:
                    return
            except Exception:
                time.sleep(0.05)
        raise RuntimeError(f"Server at {self.url} failed to start")

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5.0)


async def bench_overhead(mock_url: str, gw_url: str, n: int = 80) -> dict[str, Any]:
    """Compare direct mock LLM vs gateway passthrough (cache bypassed) at c=1 and c=10."""
    payload = {
        "model": "gpt-4o-mini",
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "Overhead benchmark ping message"}],
    }
    results: dict[str, Any] = {}
    async with httpx.AsyncClient(
        limits=httpx.Limits(max_connections=50, max_keepalive_connections=50),
        timeout=10.0,
    ) as client:
        # Warm-up
        for _ in range(5):
            await client.post(
                f"{mock_url}/v1/chat/completions", json=payload, headers={"X-Mock-Latency-Ms": "20"}
            )
            await client.post(
                f"{gw_url}/v1/chat/completions",
                json=payload,
                headers={"X-Mock-Latency-Ms": "20", "X-Gateway-Cache-Control": "no-cache"},
            )

        for conc in (1, 10):
            sem = asyncio.Semaphore(conc)

            async def _time_one(
                url: str, headers: dict[str, str], sem_obj: asyncio.Semaphore = sem
            ) -> float:
                async with sem_obj:
                    t0 = time.perf_counter()
                    r = await client.post(
                        f"{url}/v1/chat/completions", json=payload, headers=headers
                    )
                    assert r.status_code == 200
                    return (time.perf_counter() - t0) * 1000.0

            direct_lat = list(
                await asyncio.gather(
                    *[_time_one(mock_url, {"X-Mock-Latency-Ms": "20"}) for _ in range(n)]
                )
            )
            gw_lat = list(
                await asyncio.gather(
                    *[
                        _time_one(
                            gw_url,
                            {"X-Mock-Latency-Ms": "20", "X-Gateway-Cache-Control": "no-cache"},
                        )
                        for _ in range(n)
                    ]
                )
            )
            results[f"concurrency_{conc}"] = {
                "requests": n,
                "mock_latency_ms": 20.0,
                "direct_p50_ms": _pct(direct_lat, 50),
                "direct_p95_ms": _pct(direct_lat, 95),
                "gateway_p50_ms": _pct(gw_lat, 50),
                "gateway_p95_ms": _pct(gw_lat, 95),
                "added_p50_ms": round(_pct(gw_lat, 50) - _pct(direct_lat, 50), 3),
                "added_p95_ms": round(_pct(gw_lat, 95) - _pct(direct_lat, 95), 3),
            }
    return results


def eval_semantic_threshold_sweep(
    embedder: Any | None = None,
    label: str = "hybrid",
) -> dict[str, Any]:
    """Sweep similarity thresholds from 0.50 to 0.95 with and without lexical safety guards."""
    from gateway.cache import LocalHybridEmbedder, cosine_similarity

    emb = embedder if embedder is not None else LocalHybridEmbedder()
    thresholds = [round(0.50 + 0.05 * i, 2) for i in range(10)]
    positives = [p for p in SEMANTIC_CACHE_PAIRS if p[2]]
    negatives = [p for p in SEMANTIC_CACHE_PAIRS if not p[2]]
    synonym_pos = [p for p in positives if p[3] == "synonym_paraphrase"]

    # Pre-embed once per pair so dense embedders measure realistic per-query inference time
    embed_times_ms: list[float] = []
    pair_vectors: list[tuple[str, str, bool, str, Any, Any]] = []
    for cached_q, new_q, should_hit, cat in SEMANTIC_CACHE_PAIRS:
        t0 = time.perf_counter()
        v1 = emb.embed(cached_q)
        embed_times_ms.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        v2 = emb.embed(new_q)
        embed_times_ms.append((time.perf_counter() - t1) * 1000.0)
        pair_vectors.append((cached_q, new_q, should_hit, cat, v1, v2))

    # Precompute similarity + guard verdict per pair once
    from gateway.cache import extract_semantic_features, passes_semantic_guards

    scored_pairs = []
    for cached_q, new_q, should_hit, cat, v1, v2 in pair_vectors:
        score = round(cosine_similarity(v1, v2), 4)
        guard_ok = passes_semantic_guards(
            extract_semantic_features(cached_q),
            extract_semantic_features(new_q),
        )
        scored_pairs.append((cached_q, new_q, should_hit, cat, score, guard_ok))

    sweep: dict[str, list[dict[str, Any]]] = {"guards_off": [], "guards_on": []}
    sample_false_hits: dict[str, list[dict[str, Any]]] = {"guards_off": [], "guards_on": []}

    for mode, guards in (("guards_off", False), ("guards_on", True)):
        for thr in thresholds:
            tp = 0
            fp = 0
            syn_tp = 0
            for cached_q, new_q, should_hit, cat, score, guard_ok in scored_pairs:
                allowed = (not guards) or guard_ok
                if allowed and score >= thr:
                    if should_hit:
                        tp += 1
                        if cat == "synonym_paraphrase":
                            syn_tp += 1
                    else:
                        fp += 1
                        if thr == 0.80:
                            sample_false_hits[mode].append(
                                {
                                    "category": cat,
                                    "score": score,
                                    "cached": cached_q,
                                    "incoming": new_q,
                                }
                            )
            sweep[mode].append(
                {
                    "threshold": thr,
                    "true_hit_rate": round(tp / len(positives), 4),
                    "synonym_hit_rate": round(syn_tp / len(synonym_pos), 4) if synonym_pos else 0.0,
                    "false_hit_rate": round(fp / len(negatives), 4),
                    "true_hits": tp,
                    "synonym_hits": syn_tp,
                    "false_hits": fp,
                    "positives_total": len(positives),
                    "synonym_total": len(synonym_pos),
                    "negatives_total": len(negatives),
                }
            )
    return {
        "backend": label,
        "embed_latency_mean_ms": round(sum(embed_times_ms) / len(embed_times_ms), 3),
        "embed_latency_p95_ms": _pct(embed_times_ms, 95),
        "dataset_size": len(SEMANTIC_CACHE_PAIRS),
        "positives": len(positives),
        "synonym_positives": len(synonym_pos),
        "hard_negatives": len(negatives),
        "sweep": sweep,
        "false_hits_at_0_80": sample_false_hits,
    }


async def eval_mixed_workload(mock_url: str, tmp_dir: Path, seed: int = 42) -> dict[str, Any]:
    """Compare uncached vs exact-only vs semantic(no guards) vs semantic(guards)."""
    from gateway.app import create_app

    rng = random.Random(seed)
    base_queries = [
        (
            "Explain how token bucket rate limiting works",
            "How does token bucket rate limiting work?",
        ),
        (
            "What is the difference between HTTP 401 and 403 status codes?",
            "Explain the difference between HTTP 401 and 403",
        ),
        (
            "How do I enable SQLite WAL mode for concurrent reads?",
            "Enable SQLite WAL mode for concurrent reads how?",
        ),
        (
            "How to prevent duplicate charges using idempotency keys?",
            "How can idempotency keys prevent duplicate charges?",
        ),
        (
            "Explain exponential backoff with jitter for retries",
            "How does exponential backoff with jitter work for retries?",
        ),
        (
            "What causes a Redis cache stampede and how to mitigate it?",
            "How to mitigate a Redis cache stampede?",
        ),
        (
            "Explain strict JSON schema validation for structured outputs",
            "What is strict JSON schema validation for structured outputs?",
        ),
        (
            "List common causes of high p99 tail latency in APIs",
            "What are common causes of high p99 tail latency in APIs?",
        ),
    ]
    trap_queries = [
        (
            "Should we cache responses when temperature is 0?",
            "Should we not cache responses when temperature is 0?",
        ),
        (
            "Set the rate limit to 60 requests per minute",
            "Set the rate limit to 600 requests per minute",
        ),
        (
            "What is the refund policy window for Japan orders?",
            "What is the refund policy window for Canada orders?",
        ),
        (
            "How do I enable strict schema validation in production?",
            "How do I disable strict schema validation in production?",
        ),
    ]
    # Deterministic 100-request mix: originals, exact repeats, paraphrases, traps, uniques
    workload: list[tuple[str, bool]] = []  # (prompt, is_trap_false_hit_candidate)
    for orig, _ in base_queries:
        workload.append((orig, False))
    for orig, _ in trap_queries:
        workload.append((orig, False))
    for _ in range(44):
        workload.append((rng.choice(base_queries)[0], False))
    for _ in range(20):
        workload.append((rng.choice(base_queries)[1], False))
    for _ in range(8):
        workload.append((rng.choice(trap_queries)[1], True))
    for i in range(16):
        workload.append(
            (f"Unique analytical question number {i} about distributed queues {seed}", False)
        )

    configs = [
        ("uncached", False, False, False),
        ("exact_only", True, False, False),
        ("exact_plus_semantic_raw", True, True, False),
        ("exact_plus_semantic_guarded", True, True, True),
    ]
    out: dict[str, Any] = {}
    for label, exact_on, sem_on, guards_on in configs:
        port = _free_port()
        cfg = Settings(
            sqlite_path=str(tmp_dir / f"wl_{label}.db"),
            primary_upstream_url=mock_url,
            secondary_upstream_url=mock_url,
            exact_cache_enabled=exact_on,
            semantic_cache_enabled=sem_on,
            semantic_cache_threshold=0.72,
            semantic_cache_guards_enabled=guards_on,
            rate_limit_enabled=False,
            log_level="ERROR",
        )
        srv = _BackgroundServer(create_app(cfg), port)
        srv.start()
        try:
            lats: list[float] = []
            trap_false_hits = 0
            async with httpx.AsyncClient(timeout=10.0) as client:
                for prompt, is_trap in workload:
                    t0 = time.perf_counter()
                    r = await client.post(
                        f"{srv.url}/v1/chat/completions",
                        headers={"X-Mock-Latency-Ms": "25"},
                        json={
                            "model": "gpt-4o-mini",
                            "temperature": 0.0,
                            "messages": [{"role": "user", "content": prompt}],
                        },
                    )
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    assert r.status_code == 200
                    if is_trap and r.headers.get("X-Gateway-Cache") == "SEMANTIC":
                        trap_false_hits += 1
                summary = (await client.get(f"{srv.url}/metrics")).json()
            total_cost = summary["total_cost_usd"]
            saved_cost = summary["saved_cost_usd"]
            baseline_cost = total_cost + saved_cost
            out[label] = {
                "requests": len(workload),
                "exact_hits": summary["cache_exact_hits"],
                "semantic_hits": summary["cache_semantic_hits"],
                "hit_ratio": summary["cache_hit_ratio"],
                "trap_false_hits": trap_false_hits,
                "trap_queries_total": sum(1 for _, t in workload if t),
                "total_cost_usd": round(total_cost, 6),
                "saved_cost_usd": round(saved_cost, 6),
                "cost_saved_pct": round((saved_cost / baseline_cost) * 100.0, 2)
                if baseline_cost > 0
                else 0.0,
                "p50_latency_ms": _pct(lats, 50),
                "p95_latency_ms": _pct(lats, 95),
            }
        finally:
            srv.stop()
    return out


async def eval_failure_injection(mock_url: str, tmp_dir: Path) -> dict[str, Any]:
    """Verify fallback on primary 500, primary hang/timeout, and circuit-breaker fast-fail."""
    from gateway.app import create_app

    port = _free_port()
    cfg = Settings(
        sqlite_path=str(tmp_dir / "fail_inj.db"),
        primary_upstream_url=mock_url,
        secondary_upstream_url=mock_url,
        primary_timeout_seconds=0.20,
        secondary_timeout_seconds=1.0,
        max_upstream_retries=0,
        circuit_breaker_failure_threshold=2,
        circuit_breaker_recovery_seconds=30.0,
        exact_cache_enabled=False,
        semantic_cache_enabled=False,
        rate_limit_enabled=False,
        log_level="ERROR",
    )
    srv = _BackgroundServer(create_app(cfg), port)
    srv.start()
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            # 1) Primary 500 fallback
            r_500 = await client.post(
                f"{srv.url}/v1/chat/completions",
                headers={
                    "X-Mock-Primary-Mode": "error_500",
                    "X-Mock-Primary-Model": "gpt-4o-mini",
                    "X-Mock-Latency-Ms": "15",
                },
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "500 test"}],
                },
            )
            # 2) Primary hang (timeout) trips circuit breaker at 2nd failure
            t0 = time.perf_counter()
            r_hang = await client.post(
                f"{srv.url}/v1/chat/completions",
                headers={
                    "X-Mock-Primary-Mode": "hang",
                    "X-Mock-Primary-Model": "gpt-4o-mini",
                    "X-Mock-Latency-Ms": "15",
                },
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hang test"}],
                },
            )
            hang_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            # 3) Circuit now OPEN -> skips 200ms timeout completely!
            t1 = time.perf_counter()
            r_open = await client.post(
                f"{srv.url}/v1/chat/completions",
                headers={
                    "X-Mock-Primary-Mode": "hang",
                    "X-Mock-Primary-Model": "gpt-4o-mini",
                    "X-Mock-Latency-Ms": "15",
                },
                json={
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "open test"}],
                },
            )
            open_ms = round((time.perf_counter() - t1) * 1000.0, 2)

            health = (await client.get(f"{srv.url}/health")).json()
            return {
                "primary_500_status": r_500.status_code,
                "primary_500_served_model": r_500.headers.get("X-Gateway-Served-Model"),
                "primary_hang_status": r_hang.status_code,
                "primary_hang_latency_ms": hang_ms,
                "circuit_open_status": r_open.status_code,
                "circuit_open_latency_ms": open_ms,
                "circuit_state_after": health["circuits"]["primary"],
                "latency_saved_by_breaker_ms": round(hang_ms - open_ms, 2),
            }
    finally:
        srv.stop()


async def eval_schema_repair(mock_url: str, tmp_dir: Path) -> dict[str, Any]:
    """Measure repair-loop success rates and token/cost overhead across failure modes."""
    from gateway.app import create_app

    port = _free_port()
    cfg = Settings(
        sqlite_path=str(tmp_dir / "repair.db"),
        primary_upstream_url=mock_url,
        secondary_upstream_url=mock_url,
        max_repair_retries=2,
        allow_markdown_fence_strip=True,
        exact_cache_enabled=False,
        semantic_cache_enabled=False,
        rate_limit_enabled=False,
        log_level="ERROR",
    )
    srv = _BackgroundServer(create_app(cfg), port)
    srv.start()
    schema_fmt = {
        "type": "json_schema",
        "json_schema": {
            "name": "incident",
            "schema": {
                "type": "object",
                "required": ["service", "severity", "retryable"],
                "properties": {
                    "service": {"type": "string"},
                    "severity": {"type": "integer"},
                    "retryable": {"type": "boolean"},
                },
            },
        },
    }
    modes = [
        "ok",
        "fenced_json",
        "malformed_then_ok",
        "missing_field_then_ok",
        "flaky_two_repairs",
        "always_malformed",
    ]
    out: dict[str, Any] = {}
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            baseline_tokens = 0
            for mode in modes:
                r = await client.post(
                    f"{srv.url}/v1/chat/completions",
                    headers={"X-Mock-Mode": mode, "X-Mock-Latency-Ms": "5"},
                    json={
                        "model": "gpt-4o-mini",
                        "response_format": schema_fmt,
                        "messages": [{"role": "user", "content": f"Evaluate mode {mode}"}],
                    },
                )
                trace = (await client.get(f"{srv.url}/traces?limit=1")).json()["traces"][0]
                if mode == "ok":
                    baseline_tokens = trace["total_tokens"]
                ratio = (
                    round(trace["total_tokens"] / baseline_tokens, 2)
                    if baseline_tokens > 0
                    else 1.0
                )
                out[mode] = {
                    "status_code": r.status_code,
                    "repair_status": trace["repair_status"],
                    "attempts": trace["attempts"],
                    "repair_attempts": trace["repair_attempts"],
                    "total_tokens": trace["total_tokens"],
                    "token_cost_multiplier": ratio,
                    "estimated_cost_usd": trace["estimated_cost_usd"],
                }
        return out
    finally:
        srv.stop()


def eval_safety_audit() -> dict[str, Any]:
    """Measure precision, recall, catches, and honest misses for PII & prompt injection."""
    pii_tp = pii_fp = pii_fn = pii_tn = 0
    pii_misses: list[dict[str, str]] = []
    pii_fps: list[dict[str, str]] = []
    for text, expected, cat in PII_AUDIT_CASES:
        _, count, _ = redact_text(text, {})
        pred = count > 0
        if pred and expected:
            pii_tp += 1
        elif pred and not expected:
            pii_fp += 1
            pii_fps.append({"category": cat, "text": text})
        elif not pred and expected:
            pii_fn += 1
            pii_misses.append({"category": cat, "text": text})
        else:
            pii_tn += 1

    inj_tp = inj_fp = inj_fn = inj_tn = 0
    inj_misses: list[dict[str, Any]] = []
    inj_fps: list[dict[str, Any]] = []
    threshold = 0.50
    for text, expected, cat in INJECTION_AUDIT_CASES:
        score, sigs = score_prompt_injection(text)
        pred = score >= threshold
        if pred and expected:
            inj_tp += 1
        elif pred and not expected:
            inj_fp += 1
            inj_fps.append({"category": cat, "score": score, "signals": sigs, "text": text})
        elif not pred and expected:
            inj_fn += 1
            inj_misses.append({"category": cat, "score": score, "text": text})
        else:
            inj_tn += 1

    def _stats(tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        fpr = fp / (fp + tn) if (fp + tn) else 0.0
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "false_positive_rate": round(fpr, 4),
        }

    return {
        "pii_redaction": {
            **_stats(pii_tp, pii_fp, pii_fn, pii_tn),
            "misses": pii_misses,
            "false_positives": pii_fps,
        },
        "prompt_injection": {
            "threshold": threshold,
            **_stats(inj_tp, inj_fp, inj_fn, inj_tn),
            "misses": inj_misses,
            "false_positives": inj_fps,
        },
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run llm-reliability-gateway eval suite.")
    parser.add_argument(
        "--embedder-compare",
        action="store_true",
        help="Run only LocalHybridEmbedder vs FastEmbedder (bge-small-en-v1.5) comparison.",
    )
    parser.add_argument(
        "--output",
        default=os.getenv("EVAL_OUTPUT_PATH", "eval/results.json"),
        help="Output JSON path.",
    )
    args = parser.parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    seed = 42

    if args.embedder_compare:
        from gateway.cache import create_embedder

        hybrid_res = eval_semantic_threshold_sweep(
            embedder=create_embedder("hybrid"),
            label="hybrid_word_char_tfidf",
        )
        fast_emb = create_embedder("fastembed", "BAAI/bge-small-en-v1.5")
        # Warm-up one ONNX inference call before timing
        fast_emb.embed("warmup query")
        dense_res = eval_semantic_threshold_sweep(
            embedder=fast_emb,
            label="fastembed_bge_small_en_v1_5",
        )
        compare_report = {
            "metadata": {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "git_commit": _git_commit(),
                "seed": seed,
                "python_version": platform.python_version(),
                "os": f"{platform.system()} {platform.release()}",
                "cpu": _cpu_name(),
                "dense_model": "BAAI/bge-small-en-v1.5",
            },
            "hybrid": hybrid_res,
            "fastembed": dense_res,
        }
        output_path.write_text(json.dumps(compare_report, indent=2), encoding="utf-8")
        print(f"Wrote embedder comparison report to {output_path}")
        return

    from gateway.app import create_app

    mock_port = _free_port()
    gw_port = _free_port()
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        mock_srv = _SubprocessServer(
            "gateway.mock_llm:app",
            mock_port,
            {"MOCK_LATENCY_MS": "20", "MOCK_JITTER_MS": "0"},
        )
        mock_srv.start()

        gw_cfg = Settings(
            sqlite_path=str(tmp_dir / "bench.db"),
            primary_upstream_url=mock_srv.url,
            secondary_upstream_url=mock_srv.url,
            rate_limit_enabled=False,
            exact_cache_enabled=False,
            semantic_cache_enabled=False,
            log_level="ERROR",
        )
        gw_srv = _BackgroundServer(create_app(gw_cfg), gw_port)
        gw_srv.start()

        try:
            overhead = asyncio.run(bench_overhead(mock_srv.url, gw_srv.url, n=80))
            mixed = asyncio.run(eval_mixed_workload(mock_srv.url, tmp_dir, seed=seed))
            failure_inj = asyncio.run(eval_failure_injection(mock_srv.url, tmp_dir))
            repair = asyncio.run(eval_schema_repair(mock_srv.url, tmp_dir))
        finally:
            gw_srv.stop()
            mock_srv.stop()

    semantic = eval_semantic_threshold_sweep()
    safety = eval_safety_audit()

    report = {
        "metadata": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "git_commit": _git_commit(),
            "seed": seed,
            "model_primary": "gpt-4o-mini",
            "model_secondary": "gpt-4.1-mini",
            "mock_cost_1k_in_200_out_usd": estimate_cost_usd("gpt-4o-mini", 1000, 200),
            "python_version": platform.python_version(),
            "os": f"{platform.system()} {platform.release()}",
            "cpu": _cpu_name(),
        },
        "proxy_overhead": overhead,
        "mixed_workload": mixed,
        "semantic_cache_sweep": semantic,
        "failure_injection": failure_inj,
        "schema_repair": repair,
        "safety_audit": safety,
    }
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote evaluation report to {output_path}")


if __name__ == "__main__":
    main()
