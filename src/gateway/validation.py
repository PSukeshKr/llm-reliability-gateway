"""Strict JSON / JSON-Schema validation and bounded retry-repair helpers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from jsonschema import Draft7Validator, ValidationError

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    stage: str
    error_message: str | None = None
    cleaned_content: str | None = None


def strip_markdown_fence(text: str) -> str | None:
    match = _FENCE_RE.match(text)
    if match:
        return match.group(1).strip()
    return None


def validate_response_content(
    content: str,
    response_format: dict[str, Any] | None,
    allow_fence_strip: bool = True,
) -> ValidationResult:
    """Validate assistant text against requested `json_object` or `json_schema` contract."""
    if not response_format or response_format.get("type", "text") == "text":
        return ValidationResult(ok=True, stage="not_required", cleaned_content=content)

    fmt_type = response_format.get("type")
    schema: dict[str, Any] | None = None
    if fmt_type == "json_schema":
        spec = response_format.get("json_schema") or {}
        schema = spec.get("schema")

    def _check(candidate: str) -> tuple[bool, str | None]:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as exc:
            return False, f"Invalid JSON syntax at line {exc.lineno} col {exc.colno}: {exc.msg}"
        if fmt_type == "json_object" and not isinstance(parsed, dict):
            return False, f"Expected a JSON object, got {type(parsed).__name__}"
        if schema is not None:
            validator = Draft7Validator(schema)
            errors = sorted(validator.iter_errors(parsed), key=lambda e: list(e.path))
            if errors:
                err: ValidationError = errors[0]
                loc = ".".join(str(p) for p in err.path) or "$"
                return False, f"Schema validation failed at '{loc}': {err.message}"
        return True, None

    ok, err_msg = _check(content)
    if ok:
        return ValidationResult(ok=True, stage="valid_first_try", cleaned_content=content)

    if allow_fence_strip:
        stripped = strip_markdown_fence(content)
        if stripped is not None:
            ok_stripped, _ = _check(stripped)
            if ok_stripped:
                return ValidationResult(
                    ok=True,
                    stage="valid_after_fence_strip",
                    cleaned_content=stripped,
                )

    return ValidationResult(ok=False, stage="invalid", error_message=err_msg)


def build_repair_messages(
    history_messages: list[dict[str, Any]],
    bad_output: str,
    error_message: str,
    response_format: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Append the invalid output and concise validator error for multi-step repair.

    Schema is already sent in `response_format`, so we avoid duplicating the full JSON schema
    in prose to cut retry token overhead; we only attach required top-level keys if present.
    """
    hint = ""
    if response_format and response_format.get("type") == "json_schema":
        schema = (response_format.get("json_schema") or {}).get("schema") or {}
        req_keys = schema.get("required")
        if req_keys:
            hint = f" Required keys: {', '.join(str(k) for k in req_keys)}."
    repair_prompt = (
        f"Validation error: {error_message}.{hint} "
        "Return ONLY valid raw JSON with no markdown fences or prose."
    )
    return [
        *history_messages,
        {"role": "assistant", "content": bad_output},
        {"role": "user", "content": repair_prompt},
    ]
