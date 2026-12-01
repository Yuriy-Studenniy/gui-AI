"""Opt-in semantic embeddings for Personal Experience Memory.

No network request is made unless V_MEMORY_EMBEDDINGS_ENABLED is explicitly true.
The default provider speaks the NVIDIA NIM OpenAI-compatible embeddings API, but
can target a self-hosted NIM-compatible endpoint.
"""
from __future__ import annotations

import hashlib
import math
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence
from urllib.parse import urlparse

import requests


DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "nvidia/nemotron-3.5-embed-1b"
DEFAULT_STATUSES = ("active", "tentative", "contested")
MAX_DOCUMENT_CHARS = 6000
MIN_COSINE_SIMILARITY = 0.35
MAX_SEMANTIC_SCORE = 0.44


class EmbeddingProviderError(RuntimeError):
    """Raised when an opted-in embedding provider returns invalid data."""


def _truthy(value: Any) -> bool:
    return str(value or "").strip().casefold() in {"1", "true", "yes", "on", "enabled"}


def _normalise_vector(values: Sequence[Any]) -> tuple[float, ...]:
    try:
        vector = tuple(float(item) for item in values)
    except (TypeError, ValueError) as error:
        raise EmbeddingProviderError("Embedding response contains a non-numeric vector") from error
    if not vector or len(vector) > 8192:
        raise EmbeddingProviderError("Embedding response has an invalid vector dimension")
    if any(not math.isfinite(item) for item in vector):
        raise EmbeddingProviderError("Embedding response contains a non-finite value")
    norm = math.sqrt(math.fsum(item * item for item in vector))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise EmbeddingProviderError("Embedding response contains a zero-length vector")
    return tuple(item / norm for item in vector)


def memory_embedding_text(memory: Mapping[str, Any]) -> str:
    """Build the stable text representation indexed for semantic retrieval."""
    title = " ".join(str(memory.get("title") or "").split())
    summary = " ".join(str(memory.get("summary") or "").split())
    content = " ".join(str(memory.get("content") or "").split())
    tags = memory.get("tags") or ()
    tag_text = ", ".join(" ".join(str(tag).split()) for tag in tags if str(tag).strip())
    return "\n".join(part for part in (title, summary, content, tag_text) if part)[:MAX_DOCUMENT_CHARS]


def memory_embedding_hash(memory: Mapping[str, Any]) -> str:
    return hashlib.sha256(memory_embedding_text(memory).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EmbeddingSettings:
    enabled: bool
    base_url: str
    api_key: str
    model: str
    timeout: float = 8.0

    @classmethod
    def from_environment(cls, environ: Optional[Mapping[str, str]] = None) -> Optional["EmbeddingSettings"]:
        env = os.environ if environ is None else environ
        if not _truthy(env.get("V_MEMORY_EMBEDDINGS_ENABLED")):
            return None
        base_url = str(env.get("V_MEMORY_EMBEDDINGS_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
        model = str(env.get("V_MEMORY_EMBEDDINGS_MODEL") or DEFAULT_MODEL).strip()
        api_key = str(env.get("V_MEMORY_EMBEDDINGS_API_KEY") or "").strip()
        if not base_url or not model:
            return None
        parsed = urlparse(base_url)
        local_hosts = {"localhost", "127.0.0.1", "::1"}
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return None
        is_local = (parsed.hostname or "").casefold() in local_hosts
        # The hosted NVIDIA endpoint requires an explicit key. A local NIM may
        # be used without auth; arbitrary remote HTTP endpoints cannot.
        if not is_local and parsed.scheme != "https":
            return None
        if not api_key and not is_local:
            return None
        try:
            timeout = max(3.0, min(60.0, float(env.get("V_MEMORY_EMBEDDINGS_TIMEOUT") or 8.0)))
        except (TypeError, ValueError):
            timeout = 15.0
        return cls(True, base_url, api_key, model, timeout)


class NvidiaNimEmbeddingProvider:
    """Small OpenAI-compatible client for NVIDIA NIM text embeddings."""

    def __init__(
        self, *, base_url: str = DEFAULT_BASE_URL, api_key: str = "",
        model: str = DEFAULT_MODEL, timeout: float = 8.0, post=None,
    ) -> None:
        self.base_url = str(base_url or "").strip().rstrip("/")
        self.api_key = str(api_key or "").strip()
        self.model = str(model or DEFAULT_MODEL).strip()
        self.timeout = max(3.0, min(60.0, float(timeout)))
        self._post = post or requests.post
        if not self.base_url or not self.model:
            raise ValueError("base_url and model are required")

    @classmethod
    def from_environment(cls, environ: Optional[Mapping[str, str]] = None):
        settings = EmbeddingSettings.from_environment(environ)
        if settings is None:
            return None
        return cls(
            base_url=settings.base_url, api_key=settings.api_key,
            model=settings.model, timeout=settings.timeout,
        )

    @property
    def model_id(self) -> str:
        return self.model

    @property
    def endpoint(self) -> str:
        return self.base_url if self.base_url.endswith("/embeddings") else self.base_url + "/embeddings"

    def embed(self, texts: Sequence[str], *, input_type: str) -> tuple[tuple[float, ...], ...]:
        items = [" ".join(str(item or "").split())[:MAX_DOCUMENT_CHARS] for item in texts]
        if not items:
            return ()
        if len(items) > 32:
            raise ValueError("Embedding request batch is limited to 32 texts")
        if input_type not in {"query", "passage"}:
            raise ValueError("input_type must be query or passage")
        if any(not item for item in items):
            raise ValueError("Embedding input cannot contain an empty text")
        payload = {
            "model": self.model,
            "input": items,
            "input_type": input_type,
            "modality": "text",
            "encoding_format": "float",
        }
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        try:
            response = self._post(self.endpoint, json=payload, headers=headers, timeout=self.timeout)
            response.raise_for_status()
            body = response.json()
        except Exception as error:
            raise EmbeddingProviderError("Embedding provider request failed") from error
        data = body.get("data") if isinstance(body, Mapping) else None
        if not isinstance(data, list) or len(data) != len(items):
            raise EmbeddingProviderError("Embedding provider returned an unexpected item count")
        indexed = []
        for fallback_index, entry in enumerate(data):
            if not isinstance(entry, Mapping) or "embedding" not in entry:
                raise EmbeddingProviderError("Embedding provider returned an invalid item")
            index = entry.get("index", fallback_index)
            if not isinstance(index, int) or index < 0 or index >= len(items):
                raise EmbeddingProviderError("Embedding provider returned an invalid item index")
            indexed.append((index, _normalise_vector(entry["embedding"])))
        indexed.sort(key=lambda pair: pair[0])
        if [index for index, _ in indexed] != list(range(len(items))):
            raise EmbeddingProviderError("Embedding provider returned duplicate or missing indexes")
        if len({len(vector) for _, vector in indexed}) != 1:
            raise EmbeddingProviderError("Embedding provider returned inconsistent dimensions")
        return tuple(vector for _, vector in indexed)


@dataclass(frozen=True)
class SemanticMemoryMatch:
    memory: Mapping[str, Any]
    similarity: float
    score: float


class MemoryEmbeddingService:
    """Bounded hybrid retrieval over opt-in embeddings stored in PersonalMemoryStore."""

    def __init__(
        self, provider: NvidiaNimEmbeddingProvider, *,
        index_batch_size: int = 8, corpus_limit: int = 500, query_cache_size: int = 32,
    ) -> None:
        self.provider = provider
        self.model_id = provider.model_id
        self.index_batch_size = max(1, min(int(index_batch_size), 32))
        self.corpus_limit = max(1, min(int(corpus_limit), 2000))
        self.query_cache_size = max(0, min(int(query_cache_size), 128))
        self._query_cache: OrderedDict[str, tuple[float, ...]] = OrderedDict()
        self._cache_lock = threading.RLock()
        self._query_disabled_until = 0.0
        self._index_disabled_until = 0.0
        self._failure_cooldown_seconds = 60.0

    def _query_vector(self, query: str) -> tuple[float, ...]:
        key = hashlib.sha256(query.encode("utf-8")).hexdigest()
        with self._cache_lock:
            cached = self._query_cache.get(key)
            if cached is not None:
                self._query_cache.move_to_end(key)
                return cached
        vectors = self.provider.embed([query], input_type="query")
        if len(vectors) != 1:
            raise EmbeddingProviderError("Embedding provider returned no query vector")
        vector = _normalise_vector(vectors[0])
        if self.query_cache_size:
            with self._cache_lock:
                self._query_cache[key] = vector
                self._query_cache.move_to_end(key)
                while len(self._query_cache) > self.query_cache_size:
                    self._query_cache.popitem(last=False)
        return vector

    def _index_missing(self, store) -> None:
        memories = store.list_memories_missing_embeddings(
            self.model_id, statuses=DEFAULT_STATUSES, limit=self.index_batch_size
        )
        valid = [(memory, memory_embedding_text(memory)) for memory in memories]
        valid = [(memory, text) for memory, text in valid if text]
        if not valid:
            return
        vectors = self.provider.embed([text for _, text in valid], input_type="passage")
        if len(vectors) != len(valid):
            raise EmbeddingProviderError("Embedding provider returned an invalid passage batch")
        for (memory, _), vector in zip(valid, vectors):
            store.save_memory_embedding(
                memory["memory_id"], self.model_id, memory_embedding_hash(memory), vector
            )

    @staticmethod
    def _similarity(left: Sequence[float], right: Sequence[float]) -> float:
        if len(left) != len(right):
            return -1.0
        return max(-1.0, min(1.0, math.fsum(a * b for a, b in zip(left, right))))

    @staticmethod
    def _semantic_score(similarity: float) -> float:
        if similarity < MIN_COSINE_SIMILARITY:
            return 0.0
        return min(
            MAX_SEMANTIC_SCORE,
            MAX_SEMANTIC_SCORE * (similarity - MIN_COSINE_SIMILARITY) / (0.90 - MIN_COSINE_SIMILARITY),
        )

    def search(self, store, query: str, *, limit: int = 60) -> tuple[SemanticMemoryMatch, ...]:
        query_text = " ".join(str(query or "").split())[:1800]
        if not query_text:
            return ()
        if time.monotonic() < self._query_disabled_until:
            return ()
        try:
            query_vector = self._query_vector(query_text)
        except Exception:
            self._query_disabled_until = time.monotonic() + self._failure_cooldown_seconds
            return ()
        if time.monotonic() >= self._index_disabled_until:
            try:
                self._index_missing(store)
            except Exception:
                # A failed passage batch is not retried on every conversational turn.
                self._index_disabled_until = time.monotonic() + self._failure_cooldown_seconds
        records = store.list_memory_embeddings(
            self.model_id, statuses=DEFAULT_STATUSES, limit=self.corpus_limit
        )
        matches = []
        for record in records:
            memory = record["memory"]
            if memory_embedding_hash(memory) != record["text_hash"]:
                continue
            similarity = self._similarity(query_vector, record["embedding"])
            score = self._semantic_score(similarity)
            if score <= 0:
                continue
            matches.append(SemanticMemoryMatch(memory, similarity, score))
        matches.sort(key=lambda item: (-item.score, -float(item.memory.get("significance", 0)),
                                       str(item.memory.get("occurred_at") or "")))
        return tuple(matches[:max(1, min(int(limit), 200))])
