"""Model routing with retry, per-provider timeout, circuit breaker, and fallback."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UpstreamTarget:
    name: str
    base_url: str
    api_key: str
    model: str
    timeout_seconds: float


class CircuitBreaker:
    """Lightweight closed -> open -> half_open circuit breaker per upstream target."""

    def __init__(self, failure_threshold: int = 3, recovery_seconds: float = 15.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}

    def allow(self, target_name: str) -> bool:
        opened_at = self._opened_at.get(target_name)
        if opened_at is None:
            return True
        return time.monotonic() - opened_at >= self.recovery_seconds

    def record_success(self, target_name: str) -> None:
        self._failures.pop(target_name, None)
        self._opened_at.pop(target_name, None)

    def record_failure(self, target_name: str) -> None:
        count = self._failures.get(target_name, 0) + 1
        self._failures[target_name] = count
        if count >= self.failure_threshold:
            self._opened_at[target_name] = time.monotonic()
            logger.warning(
                "circuit_breaker_opened",
                extra={"target": target_name, "consecutive_failures": count},
            )

    def state(self, target_name: str) -> str:
        opened_at = self._opened_at.get(target_name)
        if opened_at is None:
            return "closed"
        if time.monotonic() - opened_at >= self.recovery_seconds:
            return "half_open"
        return "open"


@dataclass
class RouteResult:
    status_code: int
    body: dict[str, Any]
    served_model: str
    attempts: int
    fallback_triggered: bool
    fallback_reason: str | None
    upstream_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    error_type: str | None = None


_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


class ModelRouter:
    """Executes upstream chat completion calls with retry + circuit-breaker fallback."""

    def __init__(
        self,
        primary: UpstreamTarget,
        secondary: UpstreamTarget,
        client: httpx.AsyncClient,
        max_retries: int = 1,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self.primary = primary
        self.secondary = secondary
        self._client = client
        self.max_retries = max_retries
        self.breaker = circuit_breaker or CircuitBreaker()

    async def call(
        self,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> RouteResult:
        targets = [self.primary, self.secondary]
        attempts = 0
        total_upstream_ms = 0.0
        total_prompt = 0
        total_completion = 0
        fallback_triggered = False
        fallback_reason: str | None = None
        last_status = 502
        last_body: dict[str, Any] = {
            "error": {"message": "All upstream targets failed", "type": "upstream_error"}
        }
        last_error_type: str | None = "upstream_error"

        for idx, target in enumerate(targets):
            if idx > 0:
                fallback_triggered = True
            if not self.breaker.allow(target.name):
                fallback_reason = fallback_reason or f"{target.name}_circuit_open"
                last_error_type = "circuit_open"
                continue

            req_payload = dict(payload)
            req_payload["model"] = target.model
            headers = {
                "Authorization": f"Bearer {target.api_key}",
                "Content-Type": "application/json",
            }
            if extra_headers:
                headers.update(extra_headers)

            for retry_idx in range(self.max_retries + 1):
                attempts += 1
                t0 = time.perf_counter()
                try:
                    resp = await self._client.post(
                        f"{target.base_url}/v1/chat/completions",
                        json=req_payload,
                        headers=headers,
                        timeout=target.timeout_seconds,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    total_upstream_ms += elapsed_ms
                    try:
                        data = resp.json()
                    except Exception:
                        data = {
                            "error": {
                                "message": f"Non-JSON upstream response ({resp.status_code})",
                                "type": "invalid_upstream_response",
                            }
                        }
                    if resp.status_code == 200:
                        self.breaker.record_success(target.name)
                        usage = data.get("usage") or {}
                        total_prompt += int(usage.get("prompt_tokens", 0))
                        total_completion += int(usage.get("completion_tokens", 0))
                        return RouteResult(
                            status_code=200,
                            body=data,
                            served_model=str(data.get("model", target.model)),
                            attempts=attempts,
                            fallback_triggered=fallback_triggered,
                            fallback_reason=fallback_reason,
                            upstream_latency_ms=round(total_upstream_ms, 3),
                            prompt_tokens=total_prompt,
                            completion_tokens=total_completion,
                        )

                    last_status = resp.status_code
                    last_body = data
                    last_error_type = f"http_{resp.status_code}"
                    if resp.status_code in _RETRYABLE_STATUS_CODES:
                        self.breaker.record_failure(target.name)
                        if retry_idx == self.max_retries and idx == 0:
                            reason = f"{target.name}_http_{resp.status_code}"
                            fallback_reason = fallback_reason or reason
                        continue

                    # Non-retryable 4xx (e.g. invalid request)
                    return RouteResult(
                        status_code=resp.status_code,
                        body=data,
                        served_model=target.model,
                        attempts=attempts,
                        fallback_triggered=fallback_triggered,
                        fallback_reason=fallback_reason,
                        upstream_latency_ms=round(total_upstream_ms, 3),
                        prompt_tokens=total_prompt,
                        completion_tokens=total_completion,
                        error_type=last_error_type,
                    )
                except httpx.TimeoutException:
                    total_upstream_ms += (time.perf_counter() - t0) * 1000.0
                    self.breaker.record_failure(target.name)
                    last_status = 504
                    last_error_type = "timeout"
                    last_body = {
                        "error": {
                            "message": (
                                f"Upstream {target.name} timed out after {target.timeout_seconds}s"
                            ),
                            "type": "upstream_timeout",
                        }
                    }
                    if retry_idx == self.max_retries and idx == 0:
                        fallback_reason = fallback_reason or f"{target.name}_timeout"
                except httpx.HTTPError as exc:
                    total_upstream_ms += (time.perf_counter() - t0) * 1000.0
                    self.breaker.record_failure(target.name)
                    last_status = 502
                    last_error_type = "network_error"
                    last_body = {
                        "error": {
                            "message": f"Upstream {target.name} connection error: {exc}",
                            "type": "upstream_connection_error",
                        }
                    }
                    if retry_idx == self.max_retries and idx == 0:
                        fallback_reason = fallback_reason or f"{target.name}_connection_error"

        return RouteResult(
            status_code=last_status,
            body=last_body,
            served_model=self.secondary.model if fallback_triggered else self.primary.model,
            attempts=attempts,
            fallback_triggered=fallback_triggered,
            fallback_reason=fallback_reason,
            upstream_latency_ms=round(total_upstream_ms, 3),
            prompt_tokens=total_prompt,
            completion_tokens=total_completion,
            error_type=last_error_type,
        )
