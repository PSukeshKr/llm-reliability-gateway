"""Token-bucket rate limiter with in-memory default and optional Redis Lua backend."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

_REDIS_BUCKET_SCRIPT = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local capacity = tonumber(ARGV[3])
local requested = tonumber(ARGV[4])

local data = redis.call('HMGET', key, 'tokens', 'last_ts')
local tokens = tonumber(data[1])
local last_ts = tonumber(data[2])

if tokens == nil then
  tokens = capacity
  last_ts = now
else
  local elapsed = math.max(0, now - last_ts)
  tokens = math.min(capacity, tokens + elapsed * rate)
  last_ts = now
end

if tokens >= requested then
  tokens = tokens - requested
  redis.call('HMSET', key, 'tokens', tokens, 'last_ts', last_ts)
  redis.call('EXPIRE', key, math.ceil(capacity / math.max(rate, 0.0001)) + 60)
  return {1, tokens, 0}
end

local deficit = requested - tokens
local retry_after = deficit / math.max(rate, 0.0001)
redis.call('HMSET', key, 'tokens', tokens, 'last_ts', last_ts)
redis.call('EXPIRE', key, math.ceil(capacity / math.max(rate, 0.0001)) + 60)
return {0, tokens, retry_after}
"""


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    remaining: float
    retry_after_seconds: float
    backend: str


class _BucketState:
    __slots__ = ("tokens", "last_ts")

    def __init__(self, tokens: float, last_ts: float) -> None:
        self.tokens = tokens
        self.last_ts = last_ts


class TokenBucketRateLimiter:
    """Dual RPM/TPM token-bucket limiter per client key."""

    def __init__(
        self,
        rpm: int,
        burst: int,
        tpm: int,
        enabled: bool = True,
        redis_client: Any | None = None,
    ) -> None:
        self.rpm = rpm
        self.burst = burst
        self.tpm = tpm
        self.enabled = enabled
        self._redis = redis_client
        self._lua_sha: str | None = None
        self._lock = threading.Lock()
        self._req_buckets: dict[str, _BucketState] = {}
        self._tok_buckets: dict[str, _BucketState] = {}

    def _consume_memory(
        self,
        store: dict[str, _BucketState],
        key: str,
        capacity: float,
        refill_per_sec: float,
        cost: float,
    ) -> RateLimitResult:
        now = time.monotonic()
        with self._lock:
            state = store.get(key)
            if state is None:
                state = _BucketState(tokens=capacity, last_ts=now)
                store[key] = state
            else:
                elapsed = max(0.0, now - state.last_ts)
                state.tokens = min(capacity, state.tokens + elapsed * refill_per_sec)
                state.last_ts = now
            if state.tokens >= cost:
                state.tokens -= cost
                return RateLimitResult(
                    allowed=True,
                    remaining=round(state.tokens, 2),
                    retry_after_seconds=0.0,
                    backend="memory",
                )
            retry_after = (cost - state.tokens) / max(refill_per_sec, 1e-6)
            return RateLimitResult(
                allowed=False,
                remaining=round(state.tokens, 2),
                retry_after_seconds=round(retry_after, 3),
                backend="memory",
            )

    def _consume_redis(
        self,
        bucket_name: str,
        key: str,
        capacity: float,
        refill_per_sec: float,
        cost: float,
    ) -> RateLimitResult | None:
        if self._redis is None:
            return None
        try:
            if self._lua_sha is None:
                self._lua_sha = str(self._redis.script_load(_REDIS_BUCKET_SCRIPT))
            now = time.time()
            allowed, remaining, retry_after = self._redis.evalsha(
                self._lua_sha,
                1,
                f"rl:{bucket_name}:{key}",
                now,
                refill_per_sec,
                capacity,
                cost,
            )
            return RateLimitResult(
                allowed=bool(int(allowed)),
                remaining=round(float(remaining), 2),
                retry_after_seconds=round(float(retry_after), 3),
                backend="redis",
            )
        except Exception as exc:
            logger.warning("redis_rate_limit_fallback", extra={"error": str(exc)})
            return None

    def check(self, client_key: str, estimated_tokens: int = 1) -> RateLimitResult:
        if not self.enabled:
            return RateLimitResult(
                allowed=True,
                remaining=float(self.burst),
                retry_after_seconds=0.0,
                backend="disabled",
            )
        req_rate = self.rpm / 60.0
        tok_rate = self.tpm / 60.0
        tok_cost = float(max(1, estimated_tokens))

        req_res = self._consume_redis("rpm", client_key, float(self.burst), req_rate, 1.0)
        if req_res is None:
            req_res = self._consume_memory(
                self._req_buckets, client_key, float(self.burst), req_rate, 1.0
            )
        if not req_res.allowed:
            return req_res

        tok_res = self._consume_redis("tpm", client_key, float(self.tpm), tok_rate, tok_cost)
        if tok_res is None:
            tok_res = self._consume_memory(
                self._tok_buckets, client_key, float(self.tpm), tok_rate, tok_cost
            )
        if not tok_res.allowed:
            return tok_res
        return req_res
