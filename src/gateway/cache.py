"""Exact response cache and local hybrid semantic cache with optional safety guards."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Protocol

from gateway.storage import SQLiteStore

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9']+")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_CAPITALIZED_ENTITY_RE = re.compile(r"(?<!^)\b[A-Z][a-zA-Z0-9_-]{1,}\b")
_QUOTED_RE = re.compile(r"['\"]([^'\"]{2,40})['\"]")
_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ("enable", "disable"),
    ("enabled", "disabled"),
    ("on", "off"),
    ("ascending", "descending"),
    ("encrypt", "decrypt"),
    ("approve", "reject"),
    ("increase", "decrease"),
    ("allow", "deny"),
    ("start", "stop"),
    ("add", "remove"),
    ("read", "write"),
    ("push", "pull"),
    ("include", "exclude"),
    ("true", "false"),
    ("above", "below"),
    ("before", "after"),
)
_NEGATION_TOKENS = frozenset(
    {
        "no",
        "not",
        "never",
        "none",
        "without",
        "don't",
        "dont",
        "doesn't",
        "doesnt",
        "didn't",
        "didnt",
        "won't",
        "wont",
        "can't",
        "cant",
        "cannot",
        "isn't",
        "isnt",
        "aren't",
        "arent",
        "wasn't",
        "wasnt",
        "weren't",
        "werent",
        "unless",
        "except",
        "disable",
        "disabled",
        "exclude",
        "excluding",
        "avoid",
        "stop",
        "ban",
    }
)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "to",
        "of",
        "in",
        "on",
        "for",
        "at",
        "by",
        "with",
        "as",
        "it",
        "this",
        "that",
        "these",
        "those",
        "i",
        "you",
        "we",
        "me",
        "my",
        "your",
        "please",
        "can",
        "could",
        "would",
        "should",
        "what",
        "how",
        "do",
        "does",
        "did",
        "tell",
        "give",
        "about",
        "from",
        "or",
        "and",
    }
)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def build_exact_cache_key(
    model: str,
    messages: list[dict[str, Any]],
    temperature: float,
    max_tokens: int | None,
    response_format: dict[str, Any] | None,
) -> str:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": round(temperature, 4),
        "max_tokens": max_tokens,
        "response_format": response_format,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def build_semantic_partition_key(
    model: str,
    messages: list[dict[str, Any]],
    response_format: dict[str, Any] | None,
) -> str:
    system_msgs = [m for m in messages if m.get("role") in {"system", "developer"}]
    payload = {
        "model": model,
        "system": system_msgs,
        "response_format": response_format,
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()[:24]


def extract_user_query(messages: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for msg in messages:
        if msg.get("role") == "user":
            content = msg.get("content", "")
            parts.append(content if isinstance(content, str) else _canonical_json(content))
    return "\n".join(parts).strip()


SparseVector = dict[str, float]
DenseVector = tuple[float, ...]
Vector = SparseVector | DenseVector


class Embedder(Protocol):
    def embed(self, text: str) -> Vector: ...


class LocalHybridEmbedder:
    """Zero-dependency L2-normalized word (1-2 gram) + char (3-5 gram) sparse TF embedder."""

    def embed(self, text: str) -> SparseVector:
        lowered = text.lower().strip()
        if not lowered:
            return {}
        raw_words = _WORD_RE.findall(lowered)
        content_words = [w for w in raw_words if w not in _STOPWORDS] or raw_words

        vec: dict[str, float] = {}
        # Word unigrams (content-weighted higher)
        for word in content_words:
            key = f"w:{word}"
            vec[key] = vec.get(key, 0.0) + 1.5
        # Word bigrams (order sensitivity)
        for i in range(len(raw_words) - 1):
            key = f"b:{raw_words[i]}_{raw_words[i + 1]}"
            vec[key] = vec.get(key, 0.0) + 1.0
        # Character n-grams over normalized text (morphology & typo tolerance)
        compact = re.sub(r"\s+", " ", lowered)
        for n in (3, 4):
            if len(compact) >= n:
                for i in range(len(compact) - n + 1):
                    key = f"c{n}:{compact[i : i + n]}"
                    vec[key] = vec.get(key, 0.0) + 0.25

        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm == 0.0:
            return {}
        return {k: v / norm for k, v in vec.items()}


class FastEmbedder:
    """Dense ONNX embedding backend via fastembed (e.g., BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from fastembed import TextEmbedding  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "fastembed is not installed. Install with: pip install -e '.[dense]'"
            ) from exc
        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)

    def embed(self, text: str) -> DenseVector:
        cleaned = text.strip()
        if not cleaned:
            return ()
        raw_vec = next(iter(self._model.embed([cleaned])))
        vals = [float(x) for x in raw_vec]
        norm = math.sqrt(sum(v * v for v in vals))
        if norm == 0.0:
            return ()
        return tuple(v / norm for v in vals)


def create_embedder(
    backend: str = "hybrid",
    model_name: str = "BAAI/bge-small-en-v1.5",
) -> Embedder:
    """Instantiate the configured semantic-cache embedder backend."""
    if backend == "fastembed":
        return FastEmbedder(model_name=model_name)
    if backend == "hybrid":
        return LocalHybridEmbedder()
    raise ValueError(f"Unsupported semantic embedder backend: {backend}")


def cosine_similarity(a: Vector, b: Vector) -> float:
    if not a or not b:
        return 0.0
    if isinstance(a, dict) and isinstance(b, dict):
        if len(a) > len(b):
            a, b = b, a
        return sum(val * b.get(key, 0.0) for key, val in a.items())
    if isinstance(a, tuple) and isinstance(b, tuple):
        if len(a) != len(b):
            return 0.0
        return sum(x * y for x, y in zip(a, b, strict=True))
    raise TypeError("Cannot compute cosine similarity between sparse and dense vectors")


@dataclass(frozen=True)
class SemanticFeatures:
    numbers: frozenset[str]
    negations: int
    entities: frozenset[str]
    tokens: frozenset[str]


def extract_semantic_features(text: str) -> SemanticFeatures:
    numbers = frozenset(_NUMBER_RE.findall(text))
    words = _WORD_RE.findall(text.lower())
    negations = sum(1 for w in words if w in _NEGATION_TOKENS)
    entities = {m.group(0).lower() for m in _CAPITALIZED_ENTITY_RE.finditer(text)}
    entities.update(m.group(1).lower() for m in _QUOTED_RE.finditer(text))
    # Ignore common sentence-starting style capitals missed by lookbehind on multiline
    entities = {e for e in entities if e not in _STOPWORDS and len(e) >= 2}
    return SemanticFeatures(
        numbers=numbers,
        negations=negations,
        entities=frozenset(entities),
        tokens=frozenset(words),
    )


def passes_semantic_guards(a: SemanticFeatures, b: SemanticFeatures) -> bool:
    """Reject candidates flipping numbers, negations, key entities, or polar antonyms."""
    if a.numbers != b.numbers:
        return False
    if (a.negations % 2) != (b.negations % 2):
        return False
    if (a.entities or b.entities) and a.entities != b.entities:
        return False
    for left, right in _ANTONYM_PAIRS:
        a_has_l, a_has_r = left in a.tokens, right in a.tokens
        b_has_l, b_has_r = left in b.tokens, right in b.tokens
        if (a_has_l and b_has_r and not a_has_r and not b_has_l) or (
            a_has_r and b_has_l and not a_has_l and not b_has_r
        ):
            return False
    return True


@dataclass(frozen=True)
class CacheLookupResult:
    response: dict[str, Any]
    served_model: str
    prompt_tokens: int
    completion_tokens: int
    cache_status: str
    semantic_score: float | None = None
    cache_key: str = ""


class ExactCache:
    """Exact cache backed by SQLite with optional Redis acceleration."""

    def __init__(self, store: SQLiteStore, ttl_seconds: int, redis_client: Any | None = None):
        self._store = store
        self._ttl = ttl_seconds
        self._redis = redis_client

    def get(self, cache_key: str) -> CacheLookupResult | None:
        if self._redis is not None:
            try:
                raw = self._redis.get(f"xc:{cache_key}")
                if raw:
                    data = json.loads(raw)
                    return CacheLookupResult(
                        response=data["response"],
                        served_model=data["served_model"],
                        prompt_tokens=int(data["prompt_tokens"]),
                        completion_tokens=int(data["completion_tokens"]),
                        cache_status="exact",
                        cache_key=cache_key,
                    )
            except Exception as exc:
                logger.debug("redis_exact_cache_get_failed: %s", exc)
        hit = self._store.get_exact_cache(cache_key)
        if hit is None:
            return None
        return CacheLookupResult(
            response=hit["response"],
            served_model=hit["served_model"],
            prompt_tokens=hit["prompt_tokens"],
            completion_tokens=hit["completion_tokens"],
            cache_status="exact",
            cache_key=cache_key,
        )

    def set(
        self,
        cache_key: str,
        response: dict[str, Any],
        served_model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        if self._redis is not None:
            try:
                payload = json.dumps(
                    {
                        "response": response,
                        "served_model": served_model,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                    }
                )
                self._redis.setex(f"xc:{cache_key}", self._ttl, payload)
            except Exception as exc:
                logger.debug("redis_exact_cache_set_failed: %s", exc)
        self._store.set_exact_cache(
            cache_key=cache_key,
            response=response,
            served_model=served_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttl_seconds=self._ttl,
        )


@dataclass
class _SemanticEntry:
    cache_key: str
    partition_key: str
    query_text: str
    vector: Vector
    features: SemanticFeatures
    response: dict[str, Any]
    served_model: str
    prompt_tokens: int
    completion_tokens: int
    expires_at: float


class SemanticCache:
    """In-process LRU semantic cache partitioned by model/system/schema."""

    def __init__(
        self,
        threshold: float = 0.84,
        ttl_seconds: int = 3600,
        max_entries: int = 2000,
        guards_enabled: bool = True,
        embedder: Embedder | None = None,
    ) -> None:
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.guards_enabled = guards_enabled
        self._embedder: Embedder = embedder or LocalHybridEmbedder()
        self._lock = threading.Lock()
        self._partitions: dict[str, OrderedDict[str, _SemanticEntry]] = {}

    def lookup(
        self,
        partition_key: str,
        query_text: str,
        threshold_override: float | None = None,
        guards_override: bool | None = None,
    ) -> CacheLookupResult | None:
        if not query_text:
            return None
        q_vec = self._embedder.embed(query_text)
        if not q_vec:
            return None
        q_feat = extract_semantic_features(query_text)
        threshold = self.threshold if threshold_override is None else threshold_override
        use_guards = self.guards_enabled if guards_override is None else guards_override
        now = time.time()

        best_entry: _SemanticEntry | None = None
        best_score = -1.0

        with self._lock:
            bucket = self._partitions.get(partition_key)
            if not bucket:
                return None
            expired_keys: list[str] = []
            for key, entry in bucket.items():
                if entry.expires_at <= now:
                    expired_keys.append(key)
                    continue
                if use_guards and not passes_semantic_guards(q_feat, entry.features):
                    continue
                score = cosine_similarity(q_vec, entry.vector)
                if score > best_score:
                    best_score = score
                    best_entry = entry
            for ek in expired_keys:
                bucket.pop(ek, None)
            if best_entry is not None and best_score >= threshold:
                bucket.move_to_end(best_entry.cache_key)
                return CacheLookupResult(
                    response=best_entry.response,
                    served_model=best_entry.served_model,
                    prompt_tokens=best_entry.prompt_tokens,
                    completion_tokens=best_entry.completion_tokens,
                    cache_status="semantic",
                    semantic_score=round(best_score, 4),
                    cache_key=best_entry.cache_key,
                )
        return None

    def store(
        self,
        partition_key: str,
        cache_key: str,
        query_text: str,
        response: dict[str, Any],
        served_model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> None:
        if not query_text:
            return
        vec = self._embedder.embed(query_text)
        if not vec:
            return
        entry = _SemanticEntry(
            cache_key=cache_key,
            partition_key=partition_key,
            query_text=query_text,
            vector=vec,
            features=extract_semantic_features(query_text),
            response=response,
            served_model=served_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            expires_at=time.time() + self.ttl_seconds,
        )
        with self._lock:
            bucket = self._partitions.setdefault(partition_key, OrderedDict())
            bucket[cache_key] = entry
            bucket.move_to_end(cache_key)
            while len(bucket) > self.max_entries:
                bucket.popitem(last=False)
