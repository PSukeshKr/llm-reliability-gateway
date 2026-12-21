"""OpenAI-compatible request/response and internal trace schemas."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool", "developer"]
    content: str | list[dict[str, Any]] | None = ""


class JsonSchemaSpec(BaseModel):
    name: str = "response"
    schema_: dict[str, Any] = Field(alias="schema")
    strict: bool = True

    model_config = ConfigDict(populate_by_name=True, extra="allow")


class ResponseFormat(BaseModel):
    type: Literal["text", "json_object", "json_schema"] = "text"
    json_schema: JsonSchemaSpec | None = None


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "gpt-4o-mini"
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, ge=1, le=128_000)
    stream: bool = False
    response_format: ResponseFormat | None = None
    user: str | None = None


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class TraceRecord(BaseModel):
    request_id: str
    timestamp: str
    client_id: str
    requested_model: str
    served_model: str | None = None
    status_code: int
    cache_status: Literal["miss", "exact", "semantic", "bypass"] = "bypass"
    semantic_score: float | None = None
    cache_key: str | None = None
    fallback_triggered: bool = False
    fallback_reason: str | None = None
    attempts: int = 0
    repair_attempts: int = 0
    repair_status: str = "not_required"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    saved_cost_usd: float = 0.0
    pii_redactions: int = 0
    injection_score: float = 0.0
    injection_flagged: bool = False
    gateway_overhead_ms: float = 0.0
    upstream_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    error_type: str | None = None
