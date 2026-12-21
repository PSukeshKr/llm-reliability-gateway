"""SQLite WAL storage for request traces and exact response cache."""

from __future__ import annotations

import json
import queue
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from gateway.schemas import TraceRecord

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS traces (
    request_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    client_id TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    served_model TEXT,
    status_code INTEGER NOT NULL,
    cache_status TEXT NOT NULL,
    semantic_score REAL,
    cache_key TEXT,
    fallback_triggered INTEGER NOT NULL,
    fallback_reason TEXT,
    attempts INTEGER NOT NULL,
    repair_attempts INTEGER NOT NULL,
    repair_status TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    total_tokens INTEGER NOT NULL,
    estimated_cost_usd REAL NOT NULL,
    saved_cost_usd REAL NOT NULL,
    pii_redactions INTEGER NOT NULL,
    injection_score REAL NOT NULL,
    injection_flagged INTEGER NOT NULL,
    gateway_overhead_ms REAL NOT NULL,
    upstream_latency_ms REAL NOT NULL,
    total_latency_ms REAL NOT NULL,
    error_type TEXT
);
CREATE INDEX IF NOT EXISTS idx_traces_timestamp ON traces(timestamp);

CREATE TABLE IF NOT EXISTS exact_cache (
    cache_key TEXT PRIMARY KEY,
    response_json TEXT NOT NULL,
    served_model TEXT NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_exact_cache_expires ON exact_cache(expires_at);
"""


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round((pct / 100.0) * (len(sorted_vals) - 1)))))
    return round(sorted_vals[idx], 3)


class SQLiteStore:
    """Thread-safe SQLite store (WAL mode) for traces and exact caching."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.executescript(_SCHEMA_SQL)
            self._conn.commit()
        self._trace_queue: queue.Queue[TraceRecord | None] = queue.Queue(maxsize=4096)
        self._closed = False
        self._writer = threading.Thread(target=self._trace_writer_loop, daemon=True)
        self._writer.start()

    def _insert_traces_batch(self, batch: list[TraceRecord]) -> None:
        if not batch:
            return
        sql = """
            INSERT OR REPLACE INTO traces (
                request_id, timestamp, client_id, requested_model, served_model,
                status_code, cache_status, semantic_score, cache_key,
                fallback_triggered, fallback_reason, attempts, repair_attempts,
                repair_status, prompt_tokens, completion_tokens, total_tokens,
                estimated_cost_usd, saved_cost_usd, pii_redactions,
                injection_score, injection_flagged, gateway_overhead_ms,
                upstream_latency_ms, total_latency_ms, error_type
            ) VALUES (
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )
        """
        rows = [
            (
                t.request_id,
                t.timestamp,
                t.client_id,
                t.requested_model,
                t.served_model,
                t.status_code,
                t.cache_status,
                t.semantic_score,
                t.cache_key,
                int(t.fallback_triggered),
                t.fallback_reason,
                t.attempts,
                t.repair_attempts,
                t.repair_status,
                t.prompt_tokens,
                t.completion_tokens,
                t.total_tokens,
                t.estimated_cost_usd,
                t.saved_cost_usd,
                t.pii_redactions,
                t.injection_score,
                int(t.injection_flagged),
                t.gateway_overhead_ms,
                t.upstream_latency_ms,
                t.total_latency_ms,
                t.error_type,
            )
            for t in batch
        ]
        with self._lock:
            self._conn.executemany(sql, rows)
            self._conn.commit()

    def _trace_writer_loop(self) -> None:
        while True:
            item = self._trace_queue.get()
            if item is None:
                self._trace_queue.task_done()
                return
            batch = [item]
            while len(batch) < 64:
                try:
                    nxt = self._trace_queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    self._insert_traces_batch(batch)
                    self._trace_queue.task_done()
                    return
                batch.append(nxt)
            try:
                self._insert_traces_batch(batch)
            finally:
                for _ in batch:
                    self._trace_queue.task_done()

    def flush(self) -> None:
        self._trace_queue.join()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._trace_queue.put(None)
            self._writer.join(timeout=5.0)
        with self._lock:
            self._conn.close()

    def record_trace(self, trace: TraceRecord) -> None:
        if self._closed:
            return
        try:
            self._trace_queue.put_nowait(trace)
        except queue.Full:
            # Backpressure fallback: write synchronously so traces are not silently lost
            self._insert_traces_batch([trace])

    def recent_traces(self, limit: int = 50) -> list[dict[str, Any]]:
        self.flush()
        clamped = max(1, min(limit, 500))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM traces ORDER BY rowid DESC LIMIT ?",
                (clamped,),
            ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["fallback_triggered"] = bool(item["fallback_triggered"])
            item["injection_flagged"] = bool(item["injection_flagged"])
            result.append(item)
        return result

    def metrics_summary(self) -> dict[str, Any]:
        self.flush()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT status_code, cache_status, fallback_triggered, repair_attempts,
                       estimated_cost_usd, saved_cost_usd, pii_redactions,
                       injection_flagged, gateway_overhead_ms, total_latency_ms
                FROM traces
                """
            ).fetchall()
        total = len(rows)
        if total == 0:
            return {
                "total_requests": 0,
                "cache_exact_hits": 0,
                "cache_semantic_hits": 0,
                "cache_hit_ratio": 0.0,
                "fallbacks": 0,
                "repairs_triggered": 0,
                "errors_4xx_5xx": 0,
                "pii_redactions_total": 0,
                "injection_flagged_total": 0,
                "total_cost_usd": 0.0,
                "saved_cost_usd": 0.0,
                "latency_p50_ms": 0.0,
                "latency_p95_ms": 0.0,
                "overhead_p50_ms": 0.0,
                "overhead_p95_ms": 0.0,
            }
        exact_hits = sum(1 for r in rows if r["cache_status"] == "exact")
        semantic_hits = sum(1 for r in rows if r["cache_status"] == "semantic")
        total_lat = sorted(float(r["total_latency_ms"]) for r in rows)
        overhead_lat = sorted(float(r["gateway_overhead_ms"]) for r in rows)
        return {
            "total_requests": total,
            "cache_exact_hits": exact_hits,
            "cache_semantic_hits": semantic_hits,
            "cache_hit_ratio": round((exact_hits + semantic_hits) / total, 4),
            "fallbacks": sum(1 for r in rows if r["fallback_triggered"]),
            "repairs_triggered": sum(1 for r in rows if r["repair_attempts"] > 0),
            "errors_4xx_5xx": sum(1 for r in rows if r["status_code"] >= 400),
            "pii_redactions_total": sum(int(r["pii_redactions"]) for r in rows),
            "injection_flagged_total": sum(1 for r in rows if r["injection_flagged"]),
            "total_cost_usd": round(sum(float(r["estimated_cost_usd"]) for r in rows), 6),
            "saved_cost_usd": round(sum(float(r["saved_cost_usd"]) for r in rows), 6),
            "latency_p50_ms": _percentile(total_lat, 50),
            "latency_p95_ms": _percentile(total_lat, 95),
            "overhead_p50_ms": _percentile(overhead_lat, 50),
            "overhead_p95_ms": _percentile(overhead_lat, 95),
        }

    def get_exact_cache(self, cache_key: str) -> dict[str, Any] | None:
        now = time.time()
        with self._lock:
            row = self._conn.execute(
                """
                SELECT response_json, served_model, prompt_tokens, completion_tokens, expires_at
                FROM exact_cache WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) <= now:
                self._conn.execute("DELETE FROM exact_cache WHERE cache_key = ?", (cache_key,))
                self._conn.commit()
                return None
        return {
            "response": json.loads(row["response_json"]),
            "served_model": row["served_model"],
            "prompt_tokens": int(row["prompt_tokens"]),
            "completion_tokens": int(row["completion_tokens"]),
        }

    def set_exact_cache(
        self,
        cache_key: str,
        response: dict[str, Any],
        served_model: str,
        prompt_tokens: int,
        completion_tokens: int,
        ttl_seconds: int,
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO exact_cache
                (cache_key, response_json, served_model, prompt_tokens, completion_tokens,
                 created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    json.dumps(response, ensure_ascii=False),
                    served_model,
                    prompt_tokens,
                    completion_tokens,
                    now,
                    now + ttl_seconds,
                ),
            )
            self._conn.commit()
