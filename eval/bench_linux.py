"""Linux uvloop + multi-worker overhead benchmark for llm-reliability-gateway.

Compares direct mock LLM vs gateway passthrough (cache bypassed) across:
- 1 worker, asyncio loop
- 1 worker, uvloop loop
- N workers (default 4), uvloop loop

Runs mock LLM in a dedicated OS subprocess with fixed latency to isolate proxy overhead.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx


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


def _spawn_uvicorn(
    target: str,
    port: int,
    loop: str,
    workers: int,
    env_overrides: dict[str, str],
) -> tuple[str, subprocess.Popen[bytes]]:
    url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env.update(env_overrides)
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        target,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--loop",
        loop,
        "--workers",
        str(workers),
        "--log-level",
        "critical",
        "--no-access-log",
    ]
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)  # noqa: S603
    deadline = time.time() + 20.0
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"uvicorn exited early for {target} ({loop}, w={workers})")
        try:
            if httpx.get(f"{url}/health", timeout=0.5).status_code == 200:
                return url, proc
        except Exception:
            time.sleep(0.05)
    proc.terminate()
    raise RuntimeError(f"uvicorn at {url} failed to become healthy")


def _stop_proc(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()


async def _run_load(
    url: str,
    n: int,
    concurrency: int,
    headers: dict[str, str],
) -> dict[str, Any]:
    payload = {
        "model": "gpt-4o-mini",
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "Linux benchmark ping request"}],
    }
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(
        max_connections=max(50, concurrency * 2),
        max_keepalive_connections=max(50, concurrency * 2),
    )
    async with httpx.AsyncClient(limits=limits, timeout=15.0) as client:
        # Warm-up at the target concurrency so connection pools and worker sockets are hot
        async def _warm() -> None:
            async with sem:
                r = await client.post(f"{url}/v1/chat/completions", json=payload, headers=headers)
                assert r.status_code == 200

        await asyncio.gather(*[_warm() for _ in range(max(10, concurrency * 2))])

        t_wall_0 = time.perf_counter()

        async def _one() -> float:
            async with sem:
                t0 = time.perf_counter()
                r = await client.post(f"{url}/v1/chat/completions", json=payload, headers=headers)
                assert r.status_code == 200
                return (time.perf_counter() - t0) * 1000.0

        lats = list(await asyncio.gather(*[_one() for _ in range(n)]))
        wall_s = max(1e-6, time.perf_counter() - t_wall_0)
    return {
        "p50_ms": _pct(lats, 50),
        "p95_ms": _pct(lats, 95),
        "p99_ms": _pct(lats, 99),
        "rps": round(n / wall_s, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Linux uvloop + multi-worker overhead.")
    parser.add_argument("--requests", type=int, default=120)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mock-latency-ms", type=float, default=20.0)
    parser.add_argument("--output", default="eval/linux_bench.json")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    concurrencies = (1, 10, 25)

    with tempfile.TemporaryDirectory() as td:
        mock_port = _free_port()
        mock_url, mock_proc = _spawn_uvicorn(
            "gateway.mock_llm:app",
            mock_port,
            loop="uvloop",
            workers=4,
            env_overrides={
                "MOCK_LATENCY_MS": str(args.mock_latency_ms),
                "MOCK_JITTER_MS": "0",
            },
        )
        try:
            mock_hdrs = {"X-Mock-Latency-Ms": str(args.mock_latency_ms)}
            direct: dict[str, Any] = {}
            for conc in concurrencies:
                direct[f"concurrency_{conc}"] = asyncio.run(
                    _run_load(mock_url, args.requests, conc, mock_hdrs)
                )

            configs = [
                ("asyncio_w1", "asyncio", 1),
                ("uvloop_w1", "uvloop", 1),
                (f"uvloop_w{args.workers}", "uvloop", args.workers),
            ]
            gw_results: dict[str, Any] = {}
            for name, loop, workers in configs:
                gw_port = _free_port()
                gw_url, gw_proc = _spawn_uvicorn(
                    "gateway.app:app",
                    gw_port,
                    loop=loop,
                    workers=workers,
                    env_overrides={
                        "SQLITE_PATH": str(Path(td) / f"{name}.db"),
                        "PRIMARY_UPSTREAM_URL": mock_url,
                        "SECONDARY_UPSTREAM_URL": mock_url,
                        "RATE_LIMIT_ENABLED": "false",
                        "EXACT_CACHE_ENABLED": "false",
                        "SEMANTIC_CACHE_ENABLED": "false",
                        "LOG_LEVEL": "ERROR",
                    },
                )
                try:
                    gw_hdrs = {
                        "X-Mock-Latency-Ms": str(args.mock_latency_ms),
                        "X-Gateway-Cache-Control": "no-cache",
                    }
                    per_conc: dict[str, Any] = {}
                    for conc in concurrencies:
                        m = asyncio.run(_run_load(gw_url, args.requests, conc, gw_hdrs))
                        d = direct[f"concurrency_{conc}"]
                        per_conc[f"concurrency_{conc}"] = {
                            **m,
                            "direct_p50_ms": d["p50_ms"],
                            "direct_p95_ms": d["p95_ms"],
                            "direct_p99_ms": d["p99_ms"],
                            "added_p50_ms": round(m["p50_ms"] - d["p50_ms"], 3),
                            "added_p95_ms": round(m["p95_ms"] - d["p95_ms"], 3),
                            "added_p99_ms": round(m["p99_ms"] - d["p99_ms"], 3),
                        }
                    gw_results[name] = per_conc
                finally:
                    _stop_proc(gw_proc)
        finally:
            _stop_proc(mock_proc)

    report = {
        "metadata": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "git_commit": _git_commit(),
            "os": f"{platform.system()} {platform.release()}",
            "kernel": platform.version(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "requests_per_level": args.requests,
            "mock_latency_ms": args.mock_latency_ms,
        },
        "direct_mock": direct,
        "gateway_configs": gw_results,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote Linux benchmark report to {out_path}")


if __name__ == "__main__":
    main()
