"""Deterministic, controllable OpenAI-compatible Mock LLM server.

Used for reproducible offline benchmarks, failure-injection tests, and schema-repair tests.
Per-request behavior can be controlled via headers:
- X-Mock-Mode: ok | error_500 | error_429 | hang | malformed_then_ok | fenced_json |
               always_malformed | missing_field_then_ok | flaky_two_repairs
- X-Mock-Latency-Ms: float override
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

app = FastAPI(title="Mock LLM Server", version="0.1.0")


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()) * 4 // 3)


def _extract_last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                return content
            return json.dumps(content)
    return ""


def _build_valid_json_from_schema(schema: dict[str, Any], prompt: str) -> dict[str, Any]:
    props = schema.get("properties", {})
    out: dict[str, Any] = {}
    for key, spec in props.items():
        ptype = spec.get("type", "string")
        if "enum" in spec and spec["enum"]:
            out[key] = spec["enum"][0]
        elif ptype == "string":
            out[key] = f"mock_{key}_{hashlib.sha256(prompt.encode()).hexdigest()[:6]}"
        elif ptype == "integer":
            out[key] = 42
        elif ptype == "number":
            out[key] = 0.85
        elif ptype == "boolean":
            out[key] = True
        elif ptype == "array":
            out[key] = ["item_a"]
        elif ptype == "object":
            out[key] = _build_valid_json_from_schema(spec, prompt)
        else:
            out[key] = "mock"
    return out


def _repair_attempts_seen(messages: list[dict[str, Any]]) -> int:
    return sum(
        1
        for msg in messages
        if msg.get("role") == "user" and "validation error" in str(msg.get("content", "")).lower()
    )


def create_mock_app(
    base_latency_ms: float | None = None,
    jitter_ms: float | None = None,
    seed: int = 42,
) -> FastAPI:
    rng = random.Random(seed)
    default_latency = (
        base_latency_ms
        if base_latency_ms is not None
        else float(os.getenv("MOCK_LATENCY_MS", "25"))
    )
    default_jitter = jitter_ms if jitter_ms is not None else float(os.getenv("MOCK_JITTER_MS", "0"))

    mock_app = FastAPI(title="Mock LLM Server", version="0.1.0")
    call_log: dict[str, int] = {"total_calls": 0}

    @mock_app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "total_calls": call_log["total_calls"]}

    @mock_app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> JSONResponse:
        call_log["total_calls"] += 1
        body: dict[str, Any] = await request.json()
        model = str(body.get("model", "gpt-4o-mini"))
        messages: list[dict[str, Any]] = body.get("messages", [])
        response_format: dict[str, Any] | None = body.get("response_format")

        header_mode = request.headers.get("X-Mock-Mode", "")
        primary_fail_mode = request.headers.get("X-Mock-Primary-Mode", "")
        mode = (
            primary_fail_mode
            if primary_fail_mode and model == request.headers.get("X-Mock-Primary-Model", model)
            else header_mode
        )
        if not mode:
            mode = os.getenv("MOCK_DEFAULT_MODE", "ok")

        latency_override = request.headers.get("X-Mock-Latency-Ms")
        latency_ms = float(latency_override) if latency_override else default_latency
        if default_jitter > 0 and latency_override is None:
            latency_ms = max(0.0, latency_ms + rng.uniform(-default_jitter, default_jitter))

        if mode == "hang":
            await asyncio.sleep(10.0)
        elif latency_ms > 0:
            await asyncio.sleep(latency_ms / 1000.0)

        if mode == "error_500":
            return JSONResponse(
                status_code=500,
                content={"error": {"message": "Injected upstream 500 failure", "type": "server"}},
            )
        if mode == "error_429":
            return JSONResponse(
                status_code=429,
                content={"error": {"message": "Injected upstream 429 limit", "type": "rate_limit"}},
            )

        user_text = _extract_last_user_text(messages)
        repairs = _repair_attempts_seen(messages)
        schema: dict[str, Any] | None = None
        if response_format and response_format.get("type") == "json_schema":
            schema = (response_format.get("json_schema") or {}).get("schema")

        valid_obj = (
            _build_valid_json_from_schema(schema, user_text)
            if schema
            else {"answer": f"Deterministic reply from {model} for: {user_text[:80]}"}
        )

        if mode == "always_malformed":
            content = "{not valid json at all"
        elif mode == "malformed_then_ok":
            content = "{broken json" if repairs == 0 else json.dumps(valid_obj)
        elif mode == "missing_field_then_ok":
            if repairs == 0:
                partial = dict(valid_obj)
                if partial:
                    partial.pop(next(iter(partial)))
                content = json.dumps(partial)
            else:
                content = json.dumps(valid_obj)
        elif mode == "flaky_two_repairs":
            if repairs == 0:
                content = "Sorry, here is the data: {oops"
            elif repairs == 1:
                partial = dict(valid_obj)
                if partial:
                    partial.pop(next(iter(partial)))
                content = json.dumps(partial)
            else:
                content = json.dumps(valid_obj)
        elif mode == "fenced_json":
            content = f"```json\n{json.dumps(valid_obj)}\n```"
        elif response_format and response_format.get("type") in {"json_object", "json_schema"}:
            content = json.dumps(valid_obj)
        else:
            content = f"[{model}] Echo response: {user_text}"

        prompt_text = " ".join(str(m.get("content", "")) for m in messages)
        prompt_tokens = _estimate_tokens(prompt_text) + 12
        completion_tokens = _estimate_tokens(content) + 4
        digest = hashlib.sha256(f"{model}:{prompt_text}:{repairs}".encode()).hexdigest()[:12]

        return JSONResponse(
            status_code=200,
            content={
                "id": f"chatcmpl-mock-{digest}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            },
        )

    return mock_app


app = create_mock_app()
