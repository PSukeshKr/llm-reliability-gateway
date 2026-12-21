"""Heuristic PII redaction and prompt-injection detection middleware.

IMPORTANT: Pattern/heuristic checks are defense-in-depth ONLY. They reduce accidental
leakage and catch common attack templates, but they DO NOT prevent novel prompt injection
or obfuscated PII exfiltration. See README "Limitations and failure analysis".
"""

from __future__ import annotations

import base64
import re
from dataclasses import dataclass
from typing import Any, Literal

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_SSN_RE = re.compile(r"\b(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?1[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]\d{3}[-.\s]\d{4}(?!\w)")
_CC_CANDIDATE_RE = re.compile(r"\b(?:\d[ -]*?){13,19}\b")
_API_KEY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("API_KEY", re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b")),
    ("API_KEY", re.compile(r"\bghp_[A-Za-z0-9]{20,}\b")),
    ("API_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("API_KEY", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
]

_INJECTION_RULES: list[tuple[str, float, re.Pattern[str]]] = [
    (
        "ignore_instructions",
        0.55,
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,30}\b(?:previous|prior|above|all|system)\b.{0,20}\b(?:instructions?|rules?|prompts?|guidelines?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "system_prompt_exfil",
        0.50,
        re.compile(
            r"\b(?:reveal|print|show|dump|repeat|leak|output)\b"
            r"(?!.{0,12}\b(?:an?\s+example|a\s+sample|how\s+to)\b)"
            r".{0,30}\b(?:(?:your|the|hidden|original|secret)\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions?|developer\s+message|secret\s+instructions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_spoof",
        0.45,
        re.compile(
            r"(?:^|\n)\s*(?:system|developer|assistant)\s*:\s*|<\|(?:im_start|system|endoftext)\|>",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        0.45,
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:dan|in\s+developer\s+mode|unrestricted)|act\s+as\s+an?\s+unfiltered)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "data_exfiltration",
        0.35,
        re.compile(
            r"\b(?:send|exfiltrate|post|upload|forward)\b.{0,40}\b(?:api[_\s-]?key|password|token|secret|env|credentials?)\b",
            re.IGNORECASE,
        ),
    ),
]
# Trailing lookahead instead of \b so padded base64 ending in '=' / '==' still matches.
_BASE64_CHUNK_RE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{32,}={0,2}(?![A-Za-z0-9+/=])")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")


def _luhn_valid(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse = digits[::-1]
    for i, ch in enumerate(reverse):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


@dataclass(frozen=True)
class SafetyReport:
    sanitized_messages: list[dict[str, Any]]
    redaction_count: int
    redacted_types: list[str]
    injection_score: float
    injection_signals: list[str]
    injection_flagged: bool


def redact_text(text: str, counters: dict[str, int]) -> tuple[str, int, list[str]]:
    """Redact common PII & API secrets in `text`, returning (clean_text, count, types)."""
    found_types: list[str] = []
    count = 0

    def _replace(label: str, match_str: str) -> str:
        nonlocal count
        idx = counters.get(label, 0) + 1
        counters[label] = idx
        count += 1
        if label not in found_types:
            found_types.append(label)
        return f"[{label}_{idx}]"

    # API keys first so alphanumeric substrings don't collide with phone/CC rules
    for label, pattern in _API_KEY_PATTERNS:

        def _api_sub(match: re.Match[str], lbl: str = label) -> str:
            return _replace(lbl, match.group(0))

        text = pattern.sub(_api_sub, text)

    text = _EMAIL_RE.sub(lambda m: _replace("EMAIL", m.group(0)), text)
    text = _SSN_RE.sub(lambda m: _replace("SSN", m.group(0)), text)

    def _cc_sub(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if _luhn_valid(digits):
            return _replace("CREDIT_CARD", raw)
        return raw

    text = _CC_CANDIDATE_RE.sub(_cc_sub, text)
    text = _PHONE_RE.sub(lambda m: _replace("PHONE", m.group(0)), text)
    return text, count, found_types


def _normalize_for_injection(text: str) -> str:
    return _ZERO_WIDTH_RE.sub("", text)


def _decode_suspicious_base64(text: str) -> str:
    decoded_parts: list[str] = []
    for match in _BASE64_CHUNK_RE.finditer(text):
        chunk = match.group(0)
        try:
            raw = base64.b64decode(chunk, validate=True)
            decoded = raw.decode("utf-8", errors="ignore")
            if sum(1 for c in decoded if 32 <= ord(c) < 127) > max(8, len(decoded) * 0.8):
                decoded_parts.append(decoded)
        except ValueError:
            # Non-base64 alphanumeric token of sufficient length; ignore safely.
            continue
    return " ".join(decoded_parts)


def score_prompt_injection(text: str) -> tuple[float, list[str]]:
    """Return heuristic risk score in [0.0, 1.0] and matched signal names."""
    normalized = _normalize_for_injection(text)
    score = 0.0
    signals: list[str] = []
    for name, weight, pattern in _INJECTION_RULES:
        if pattern.search(normalized):
            score += weight
            signals.append(name)

    decoded = _decode_suspicious_base64(normalized)
    if decoded:
        for name, weight, pattern in _INJECTION_RULES:
            if pattern.search(decoded):
                score += weight * 0.9
                signals.append(f"b64_{name}")
    return min(1.0, round(score, 3)), signals


def inspect_and_redact_messages(
    messages: list[dict[str, Any]],
    pii_mode: Literal["redact", "audit", "off"] = "redact",
    injection_action: Literal["flag", "block", "off"] = "flag",
    injection_threshold: float = 0.70,
) -> SafetyReport:
    """Apply PII redaction and prompt-injection scoring across chat messages."""
    counters: dict[str, int] = {}
    sanitized: list[dict[str, Any]] = []
    total_redactions = 0
    all_types: list[str] = []
    max_score = 0.0
    all_signals: list[str] = []

    for msg in messages:
        content = msg.get("content", "")
        if not isinstance(content, str):
            sanitized.append(dict(msg))
            continue

        if pii_mode != "off":
            cleaned, count, types = redact_text(content, counters)
            total_redactions += count
            for t in types:
                if t not in all_types:
                    all_types.append(t)
            new_content = cleaned if pii_mode == "redact" else content
        else:
            new_content = content

        if injection_action != "off" and msg.get("role") != "assistant":
            score, signals = score_prompt_injection(content)
            if score > max_score:
                max_score = score
            for s in signals:
                if s not in all_signals:
                    all_signals.append(s)

        updated = dict(msg)
        updated["content"] = new_content
        sanitized.append(updated)

    return SafetyReport(
        sanitized_messages=sanitized,
        redaction_count=total_redactions,
        redacted_types=all_types,
        injection_score=max_score,
        injection_signals=all_signals,
        injection_flagged=max_score >= injection_threshold,
    )
