"""FastAPI application implementing the LLM Reliability & Cost-Routing Gateway."""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import httpx
import redis
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse

from gateway import __version__
from gateway.cache import (
    ExactCache,
    SemanticCache,
    build_exact_cache_key,
    build_semantic_partition_key,
    create_embedder,
    extract_user_query,
)
from gateway.config import Settings
from gateway.cost import estimate_cost_usd
from gateway.logging_utils import configure_logging, request_id_var
from gateway.rate_limit import TokenBucketRateLimiter
from gateway.router import CircuitBreaker, ModelRouter, UpstreamTarget
from gateway.safety import inspect_and_redact_messages
from gateway.schemas import ChatCompletionRequest, TraceRecord
from gateway.storage import SQLiteStore
from gateway.validation import build_repair_messages, validate_response_content

logger = logging.getLogger(__name__)


def _error_response(
    status_code: int,
    message: str,
    err_type: str,
    request_id: str,
    extra_headers: dict[str, str] | None = None,
) -> JSONResponse:
    headers = {"X-Request-ID": request_id}
    if extra_headers:
        headers.update(extra_headers)
    return JSONResponse(
        status_code=status_code,
        content={"error": {"message": message, "type": err_type, "request_id": request_id}},
        headers=headers,
    )


def _extract_client_id(request: Request) -> str:
    auth = request.headers.get("Authorization", "")
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token:
            return f"key:{token[:12]}"
    x_key = request.headers.get("X-Client-ID", "").strip()
    if x_key:
        return x_key[:64]
    client_host = request.client.host if request.client else "unknown"
    return f"ip:{client_host}"


def _extract_assistant_content(body: dict[str, Any]) -> str:
    choices = body.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content", "")
    return content if isinstance(content, str) else ""


def _set_assistant_content(body: dict[str, Any], content: str) -> dict[str, Any]:
    out = dict(body)
    choices = list(out.get("choices") or [])
    if choices:
        first = dict(choices[0])
        msg = dict(first.get("message") or {})
        msg["content"] = content
        first["message"] = msg
        choices[0] = first
        out["choices"] = choices
    return out


def _estimate_request_tokens(messages: list[dict[str, Any]]) -> int:
    total_chars = sum(len(str(m.get("content", ""))) for m in messages)
    return max(1, total_chars // 4 + 16)


def _passthrough_mock_headers(request: Request) -> dict[str, str]:
    out: dict[str, str] = {}
    for hdr in (
        "X-Mock-Mode",
        "X-Mock-Latency-Ms",
        "X-Mock-Primary-Mode",
        "X-Mock-Primary-Model",
    ):
        val = request.headers.get(hdr)
        if val:
            out[hdr] = val
    return out


def _init_redis(redis_url: str) -> Any | None:
    if not redis_url:
        return None
    try:
        client = redis.Redis.from_url(redis_url, decode_responses=True, socket_timeout=1.0)
        client.ping()
        return client
    except Exception as exc:
        logger.warning("redis_unavailable_using_local_fallback", extra={"error": str(exc)})
        return None


def create_app(
    settings: Settings | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    configure_logging(cfg.log_level)

    store = SQLiteStore(cfg.sqlite_path)
    redis_client = _init_redis(cfg.redis_url)
    exact_cache = ExactCache(
        store=store, ttl_seconds=cfg.cache_ttl_seconds, redis_client=redis_client
    )
    embedder = (
        create_embedder(cfg.semantic_embedder_backend, cfg.semantic_embedder_model)
        if cfg.semantic_cache_enabled
        else None
    )
    semantic_cache = SemanticCache(
        threshold=cfg.semantic_cache_threshold,
        ttl_seconds=cfg.cache_ttl_seconds,
        max_entries=cfg.semantic_cache_max_entries,
        guards_enabled=cfg.semantic_cache_guards_enabled,
        embedder=embedder,
    )
    rate_limiter = TokenBucketRateLimiter(
        rpm=cfg.rate_limit_rpm,
        burst=cfg.rate_limit_burst,
        tpm=cfg.rate_limit_tpm,
        enabled=cfg.rate_limit_enabled,
        redis_client=redis_client,
    )
    breaker = CircuitBreaker(
        failure_threshold=cfg.circuit_breaker_failure_threshold,
        recovery_seconds=cfg.circuit_breaker_recovery_seconds,
    )
    http_client = httpx.AsyncClient(
        transport=transport,
        limits=httpx.Limits(max_connections=200, max_keepalive_connections=50),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        await http_client.aclose()
        store.close()
        if redis_client is not None:
            redis_client.close()

    app = FastAPI(
        title="LLM Reliability & Cost-Routing Gateway",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.store = store
    app.state.semantic_cache = semantic_cache
    app.state.breaker = breaker
    app.state.rate_limiter = rate_limiter

    def _emit_trace(trace: TraceRecord) -> None:
        store.record_trace(trace)
        logger.info("request_completed", extra=trace.model_dump())

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "redis_connected": redis_client is not None,
            "circuits": {
                "primary": breaker.state("primary"),
                "secondary": breaker.state("secondary"),
            },
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        now = int(time.time())
        models = sorted({cfg.primary_model, cfg.secondary_model})
        return {
            "object": "list",
            "data": [
                {"id": m, "object": "model", "created": now, "owned_by": "gateway"} for m in models
            ],
        }

    @app.get("/metrics")
    async def metrics() -> dict[str, Any]:
        return store.metrics_summary()

    @app.get("/traces")
    async def traces(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        return {"traces": store.recent_traces(limit=limit)}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        t_start = time.perf_counter()
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        tok_ctx = request_id_var.set(request_id)
        ts = datetime.now(UTC).isoformat()
        client_id = _extract_client_id(request)

        try:
            # Optional gateway bearer-key auth
            if cfg.allowed_api_keys:
                auth = request.headers.get("Authorization", "")
                provided = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
                if provided not in cfg.allowed_api_keys:
                    _emit_trace(
                        TraceRecord(
                            request_id=request_id,
                            timestamp=ts,
                            client_id=client_id,
                            requested_model="unknown",
                            status_code=401,
                            error_type="unauthorized",
                            total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                            gateway_overhead_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                        )
                    )
                    return _error_response(
                        401, "Invalid gateway API key", "unauthorized", request_id
                    )

            try:
                raw_body: dict[str, Any] = await request.json()
                req = ChatCompletionRequest.model_validate(raw_body)
            except Exception as exc:
                _emit_trace(
                    TraceRecord(
                        request_id=request_id,
                        timestamp=ts,
                        client_id=client_id,
                        requested_model="invalid",
                        status_code=400,
                        error_type="invalid_request",
                        total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                        gateway_overhead_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    )
                )
                return _error_response(
                    400, f"Invalid request payload: {exc}", "invalid_request", request_id
                )

            if req.stream:
                _emit_trace(
                    TraceRecord(
                        request_id=request_id,
                        timestamp=ts,
                        client_id=client_id,
                        requested_model=req.model,
                        status_code=400,
                        error_type="streaming_not_supported",
                        total_latency_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                        gateway_overhead_ms=round((time.perf_counter() - t_start) * 1000.0, 3),
                    )
                )
                return _error_response(
                    400,
                    "Streaming (stream=true) is intentionally out of scope in v0.1.0; see ADR-002.",
                    "streaming_not_supported",
                    request_id,
                )

            messages = [m.model_dump() for m in req.messages]

            # Stage 3: Token-bucket rate limit
            rl_res = rate_limiter.check(client_id, _estimate_request_tokens(messages))
            if not rl_res.allowed:
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
                _emit_trace(
                    TraceRecord(
                        request_id=request_id,
                        timestamp=ts,
                        client_id=client_id,
                        requested_model=req.model,
                        status_code=429,
                        error_type="rate_limited",
                        total_latency_ms=total_ms,
                        gateway_overhead_ms=total_ms,
                    )
                )
                return _error_response(
                    429,
                    "Rate limit exceeded. Retry later.",
                    "rate_limit_exceeded",
                    request_id,
                    extra_headers={
                        "Retry-After": str(max(1, int(round(rl_res.retry_after_seconds)))),
                        "X-RateLimit-Backend": rl_res.backend,
                    },
                )

            # Stage 4: Safety middleware (PII redaction + prompt-injection heuristic scoring)
            safety = inspect_and_redact_messages(
                messages=messages,
                pii_mode=cfg.pii_redaction_mode,
                injection_action=cfg.injection_action,
                injection_threshold=cfg.injection_score_threshold,
            )
            if cfg.injection_action == "block" and safety.injection_flagged:
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
                _emit_trace(
                    TraceRecord(
                        request_id=request_id,
                        timestamp=ts,
                        client_id=client_id,
                        requested_model=req.model,
                        status_code=403,
                        pii_redactions=safety.redaction_count,
                        injection_score=safety.injection_score,
                        injection_flagged=True,
                        error_type="injection_blocked",
                        total_latency_ms=total_ms,
                        gateway_overhead_ms=total_ms,
                    )
                )
                return _error_response(
                    403,
                    "Request flagged by heuristic prompt-injection filter.",
                    "injection_detected",
                    request_id,
                    extra_headers={"X-Gateway-Injection-Score": str(safety.injection_score)},
                )

            sanitized_msgs = safety.sanitized_messages
            response_format_dict = (
                req.response_format.model_dump(by_alias=True, exclude_none=True)
                if req.response_format
                else None
            )
            bypass_cache = request.headers.get("X-Gateway-Cache-Control", "").lower() == "no-cache"
            cache_eligible = (not bypass_cache) and (req.temperature <= cfg.cache_max_temperature)
            cache_key = build_exact_cache_key(
                model=req.model,
                messages=sanitized_msgs,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
                response_format=response_format_dict,
            )
            partition_key = build_semantic_partition_key(
                model=req.model,
                messages=sanitized_msgs,
                response_format=response_format_dict,
            )
            query_text = extract_user_query(sanitized_msgs)

            common_headers = {
                "X-Request-ID": request_id,
                "X-Gateway-PII-Redactions": str(safety.redaction_count),
                "X-Gateway-Injection-Score": str(safety.injection_score),
            }

            # Stage 5: Exact cache lookup
            if cache_eligible and cfg.exact_cache_enabled:
                exact_hit = exact_cache.get(cache_key)
                if exact_hit is not None:
                    saved = estimate_cost_usd(
                        exact_hit.served_model, exact_hit.prompt_tokens, exact_hit.completion_tokens
                    )
                    total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
                    _emit_trace(
                        TraceRecord(
                            request_id=request_id,
                            timestamp=ts,
                            client_id=client_id,
                            requested_model=req.model,
                            served_model=exact_hit.served_model,
                            status_code=200,
                            cache_status="exact",
                            cache_key=cache_key[:16],
                            saved_cost_usd=saved,
                            pii_redactions=safety.redaction_count,
                            injection_score=safety.injection_score,
                            injection_flagged=safety.injection_flagged,
                            gateway_overhead_ms=total_ms,
                            upstream_latency_ms=0.0,
                            total_latency_ms=total_ms,
                        )
                    )
                    return JSONResponse(
                        status_code=200,
                        content=exact_hit.response,
                        headers={**common_headers, "X-Gateway-Cache": "EXACT"},
                    )

            # Stage 6: Semantic cache lookup
            if cache_eligible and cfg.semantic_cache_enabled:
                sem_hit = semantic_cache.lookup(partition_key, query_text)
                if sem_hit is not None:
                    saved = estimate_cost_usd(
                        sem_hit.served_model, sem_hit.prompt_tokens, sem_hit.completion_tokens
                    )
                    total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
                    _emit_trace(
                        TraceRecord(
                            request_id=request_id,
                            timestamp=ts,
                            client_id=client_id,
                            requested_model=req.model,
                            served_model=sem_hit.served_model,
                            status_code=200,
                            cache_status="semantic",
                            semantic_score=sem_hit.semantic_score,
                            cache_key=sem_hit.cache_key[:16],
                            saved_cost_usd=saved,
                            pii_redactions=safety.redaction_count,
                            injection_score=safety.injection_score,
                            injection_flagged=safety.injection_flagged,
                            gateway_overhead_ms=total_ms,
                            upstream_latency_ms=0.0,
                            total_latency_ms=total_ms,
                        )
                    )
                    return JSONResponse(
                        status_code=200,
                        content=sem_hit.response,
                        headers={
                            **common_headers,
                            "X-Gateway-Cache": "SEMANTIC",
                            "X-Gateway-Semantic-Score": str(sem_hit.semantic_score),
                        },
                    )

            # Stage 7: Model router with retry, circuit breaker & fallback
            primary_target = UpstreamTarget(
                name="primary",
                base_url=cfg.primary_upstream_url,
                api_key=cfg.primary_api_key,
                model=req.model if req.model != cfg.secondary_model else cfg.primary_model,
                timeout_seconds=cfg.primary_timeout_seconds,
            )
            secondary_target = UpstreamTarget(
                name="secondary",
                base_url=cfg.secondary_upstream_url,
                api_key=cfg.secondary_api_key,
                model=cfg.secondary_model,
                timeout_seconds=cfg.secondary_timeout_seconds,
            )
            router = ModelRouter(
                primary=primary_target,
                secondary=secondary_target,
                client=http_client,
                max_retries=cfg.max_upstream_retries,
                circuit_breaker=breaker,
            )
            upstream_payload: dict[str, Any] = {
                "model": primary_target.model,
                "messages": sanitized_msgs,
                "temperature": req.temperature,
            }
            if req.max_tokens is not None:
                upstream_payload["max_tokens"] = req.max_tokens
            if response_format_dict is not None:
                upstream_payload["response_format"] = response_format_dict

            mock_hdrs = _passthrough_mock_headers(request)
            route_res = await router.call(upstream_payload, extra_headers=mock_hdrs)

            total_attempts = route_res.attempts
            total_upstream_ms = route_res.upstream_latency_ms
            total_prompt = route_res.prompt_tokens
            total_completion = route_res.completion_tokens
            fallback_triggered = route_res.fallback_triggered
            fallback_reason = route_res.fallback_reason

            if route_res.status_code != 200:
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
                overhead_ms = round(max(0.0, total_ms - total_upstream_ms), 3)
                cost = estimate_cost_usd(route_res.served_model, total_prompt, total_completion)
                _emit_trace(
                    TraceRecord(
                        request_id=request_id,
                        timestamp=ts,
                        client_id=client_id,
                        requested_model=req.model,
                        served_model=route_res.served_model,
                        status_code=route_res.status_code,
                        cache_status="miss" if cache_eligible else "bypass",
                        cache_key=cache_key[:16],
                        fallback_triggered=fallback_triggered,
                        fallback_reason=fallback_reason,
                        attempts=total_attempts,
                        prompt_tokens=total_prompt,
                        completion_tokens=total_completion,
                        total_tokens=total_prompt + total_completion,
                        estimated_cost_usd=cost,
                        pii_redactions=safety.redaction_count,
                        injection_score=safety.injection_score,
                        injection_flagged=safety.injection_flagged,
                        gateway_overhead_ms=overhead_ms,
                        upstream_latency_ms=round(total_upstream_ms, 3),
                        total_latency_ms=total_ms,
                        error_type=route_res.error_type,
                    )
                )
                return JSONResponse(
                    status_code=route_res.status_code,
                    content=route_res.body,
                    headers={
                        **common_headers,
                        "X-Gateway-Cache": "MISS" if cache_eligible else "BYPASS",
                        "X-Gateway-Fallback": str(fallback_triggered).lower(),
                    },
                )

            # Stage 8: Strict JSON schema validation + bounded retry-repair
            final_body = route_res.body
            served_model = route_res.served_model
            repair_attempts = 0
            assistant_text = _extract_assistant_content(final_body)
            val = validate_response_content(
                assistant_text,
                response_format_dict,
                allow_fence_strip=cfg.allow_markdown_fence_strip,
            )
            repair_status = val.stage

            if (
                val.ok
                and val.cleaned_content is not None
                and val.stage == "valid_after_fence_strip"
            ):
                final_body = _set_assistant_content(final_body, val.cleaned_content)

            repair_history = sanitized_msgs
            while not val.ok and repair_attempts < cfg.max_repair_retries:
                repair_attempts += 1
                repair_history = build_repair_messages(
                    history_messages=repair_history,
                    bad_output=assistant_text,
                    error_message=val.error_message or "Invalid JSON",
                    response_format=response_format_dict,
                )
                repair_payload = dict(upstream_payload)
                repair_payload["messages"] = repair_history
                repair_res = await router.call(repair_payload, extra_headers=mock_hdrs)
                total_attempts += repair_res.attempts
                total_upstream_ms += repair_res.upstream_latency_ms
                total_prompt += repair_res.prompt_tokens
                total_completion += repair_res.completion_tokens
                fallback_triggered = fallback_triggered or repair_res.fallback_triggered
                fallback_reason = fallback_reason or repair_res.fallback_reason
                if repair_res.status_code != 200:
                    repair_status = "repair_upstream_error"
                    break
                final_body = repair_res.body
                served_model = repair_res.served_model
                assistant_text = _extract_assistant_content(final_body)
                val = validate_response_content(
                    assistant_text,
                    response_format_dict,
                    allow_fence_strip=cfg.allow_markdown_fence_strip,
                )
                if val.ok:
                    if val.cleaned_content is not None and val.stage == "valid_after_fence_strip":
                        final_body = _set_assistant_content(final_body, val.cleaned_content)
                    repair_status = "repaired_via_retry"
                else:
                    repair_status = "repair_exhausted"

            if not val.ok:
                total_cost = estimate_cost_usd(served_model, total_prompt, total_completion)
                total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
                overhead_ms = round(max(0.0, total_ms - total_upstream_ms), 3)
                _emit_trace(
                    TraceRecord(
                        request_id=request_id,
                        timestamp=ts,
                        client_id=client_id,
                        requested_model=req.model,
                        served_model=served_model,
                        status_code=502,
                        cache_status="miss" if cache_eligible else "bypass",
                        cache_key=cache_key[:16],
                        fallback_triggered=fallback_triggered,
                        fallback_reason=fallback_reason,
                        attempts=total_attempts,
                        repair_attempts=repair_attempts,
                        repair_status=repair_status,
                        prompt_tokens=total_prompt,
                        completion_tokens=total_completion,
                        total_tokens=total_prompt + total_completion,
                        estimated_cost_usd=total_cost,
                        pii_redactions=safety.redaction_count,
                        injection_score=safety.injection_score,
                        injection_flagged=safety.injection_flagged,
                        gateway_overhead_ms=overhead_ms,
                        upstream_latency_ms=round(total_upstream_ms, 3),
                        total_latency_ms=total_ms,
                        error_type="schema_validation_failed",
                    )
                )
                return _error_response(
                    502,
                    f"Model output failed schema validation after {repair_attempts} "
                    f"repair retries: {val.error_message}",
                    "schema_validation_failed",
                    request_id,
                    extra_headers={
                        **common_headers,
                        "X-Gateway-Repair-Attempts": str(repair_attempts),
                        "X-Gateway-Repair-Status": repair_status,
                    },
                )

            # Stage 9: Write validated response into caches
            usage = final_body.get("usage") or {}
            single_prompt = int(usage.get("prompt_tokens", total_prompt))
            single_completion = int(usage.get("completion_tokens", total_completion))
            if cache_eligible and cfg.exact_cache_enabled:
                exact_cache.set(
                    cache_key, final_body, served_model, single_prompt, single_completion
                )
            if cache_eligible and cfg.semantic_cache_enabled:
                semantic_cache.store(
                    partition_key,
                    cache_key,
                    query_text,
                    final_body,
                    served_model,
                    single_prompt,
                    single_completion,
                )

            # Stage 10: Cost accounting & trace persistence
            total_cost = estimate_cost_usd(served_model, total_prompt, total_completion)
            total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
            overhead_ms = round(max(0.0, total_ms - total_upstream_ms), 3)
            _emit_trace(
                TraceRecord(
                    request_id=request_id,
                    timestamp=ts,
                    client_id=client_id,
                    requested_model=req.model,
                    served_model=served_model,
                    status_code=200,
                    cache_status="miss" if cache_eligible else "bypass",
                    cache_key=cache_key[:16],
                    fallback_triggered=fallback_triggered,
                    fallback_reason=fallback_reason,
                    attempts=total_attempts,
                    repair_attempts=repair_attempts,
                    repair_status=repair_status,
                    prompt_tokens=total_prompt,
                    completion_tokens=total_completion,
                    total_tokens=total_prompt + total_completion,
                    estimated_cost_usd=total_cost,
                    pii_redactions=safety.redaction_count,
                    injection_score=safety.injection_score,
                    injection_flagged=safety.injection_flagged,
                    gateway_overhead_ms=overhead_ms,
                    upstream_latency_ms=round(total_upstream_ms, 3),
                    total_latency_ms=total_ms,
                )
            )
            return JSONResponse(
                status_code=200,
                content=final_body,
                headers={
                    **common_headers,
                    "X-Gateway-Cache": "MISS" if cache_eligible else "BYPASS",
                    "X-Gateway-Served-Model": served_model,
                    "X-Gateway-Fallback": str(fallback_triggered).lower(),
                    "X-Gateway-Repair-Attempts": str(repair_attempts),
                    "X-Gateway-Repair-Status": repair_status,
                },
            )
        finally:
            request_id_var.reset(tok_ctx)

    return app


app = create_app()
