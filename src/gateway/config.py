"""Typed environment configuration using pydantic-settings."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Gateway configuration loaded from environment variables (fails fast on invalid values)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Server
    gateway_host: str = "127.0.0.1"
    gateway_port: int = Field(default=8080, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # Primary & secondary upstream providers
    primary_upstream_url: str = "http://127.0.0.1:8090"
    primary_api_key: str = "mock-key"
    primary_model: str = "gpt-4o-mini"
    primary_timeout_seconds: float = Field(default=5.0, gt=0.05, le=120.0)

    secondary_upstream_url: str = "http://127.0.0.1:8090"
    secondary_api_key: str = "mock-key"
    secondary_model: str = "gpt-4.1-mini"
    secondary_timeout_seconds: float = Field(default=5.0, gt=0.05, le=120.0)

    # Resilience & routing
    max_upstream_retries: int = Field(default=1, ge=0, le=5)
    circuit_breaker_failure_threshold: int = Field(default=3, ge=1, le=50)
    circuit_breaker_recovery_seconds: float = Field(default=15.0, gt=0.1, le=600.0)

    # Schema validation & bounded repair
    max_repair_retries: int = Field(default=2, ge=0, le=5)
    allow_markdown_fence_strip: bool = True

    # Storage
    sqlite_path: str = "data/gateway.db"
    redis_url: str = ""

    # Token-bucket rate limiting
    rate_limit_enabled: bool = True
    rate_limit_rpm: int = Field(default=120, ge=1)
    rate_limit_burst: int = Field(default=20, ge=1)
    rate_limit_tpm: int = Field(default=100_000, ge=1)

    # Caching
    exact_cache_enabled: bool = True
    semantic_cache_enabled: bool = True
    cache_ttl_seconds: int = Field(default=3600, ge=1)
    cache_max_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    semantic_cache_threshold: float = Field(default=0.84, ge=0.0, le=1.0)
    semantic_cache_guards_enabled: bool = True
    semantic_cache_max_entries: int = Field(default=2000, ge=10, le=50_000)
    semantic_embedder_backend: Literal["hybrid", "fastembed"] = "hybrid"
    semantic_embedder_model: str = "BAAI/bge-small-en-v1.5"

    # Safety middleware (heuristic defense-in-depth, NOT prevention)
    pii_redaction_mode: Literal["redact", "audit", "off"] = "redact"
    injection_action: Literal["flag", "block", "off"] = "flag"
    injection_score_threshold: float = Field(default=0.70, ge=0.0, le=1.0)

    # Optional gateway API key auth (comma-separated)
    gateway_api_keys: str = ""

    @field_validator("primary_upstream_url", "secondary_upstream_url")
    @classmethod
    def validate_http_url(cls, value: str) -> str:
        stripped = value.rstrip("/")
        if not (stripped.startswith("http://") or stripped.startswith("https://")):
            raise ValueError("Upstream URL must start with http:// or https://")
        return stripped

    @property
    def allowed_api_keys(self) -> set[str]:
        return {k.strip() for k in self.gateway_api_keys.split(",") if k.strip()}
