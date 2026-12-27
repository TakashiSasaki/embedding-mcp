"""OpenAI Embeddings API backend with minimal-privilege env loading and offline inspection."""

from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
from dataclasses import dataclass, field
import logging
import math
import os
from pathlib import Path
import sqlite3
import struct
import threading
import time
from typing import Any

from dotenv import dotenv_values
import httpx

from contracts import (
    MODELS,
    Failure,
    MAX_TEXT_BYTES,
    check_openai_capabilities,
    digest,
    encode_f32,
)
from similarity import truncate
from tokenizers_engine import TokenizerRegistry

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_TOKENIZER_ID = "cl100k_base"
OPENAI_CACHE_SCHEMA_VERSION = 1
DEFAULT_OPENAI_CACHE_MAX_ENTRIES = 32768
DEFAULT_OPENAI_CACHE_MAX_BYTES = 256 * 1024 * 1024
DEFAULT_OPENAI_CACHE_MEMORY_ENTRIES = 1024
MAX_RETRIES = 2
MAX_CONCURRENCY = 4
logger = logging.getLogger(__name__)


def openai_cache_key(
    *,
    base_url: str,
    model: str,
    text: str,
    upstream_params: dict[str, Any] | None = None,
) -> str:
    """Compute a canonical SHA-256 cache key for an OpenAI embeddings request item."""
    payload: dict[str, Any] = {
        "v": OPENAI_CACHE_SCHEMA_VERSION,
        "backend": "openai",
        "base_url": base_url.rstrip("/"),
        "api_model": model,
        "encoding_format": "base64",
        "text": text,
    }
    if upstream_params:
        payload["upstream_params"] = upstream_params
    return digest(payload)


def _validate_vector_bytes(raw: bytes, expected_dim: int) -> bool:
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        return False
    if len(raw) != 4 * expected_dim:
        return False
    vec = struct.unpack(f"<{expected_dim}f", raw)
    if not all(math.isfinite(v) for v in vec):
        return False
    norm = math.hypot(*vec)
    return math.isfinite(norm) and math.isclose(norm, 1.0, abs_tol=1e-3)


class OpenAIEmbeddingCache:
    """Bounded hot LRU + optional durable SQLite cache storing only hashed keys and float32 vectors."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        max_entries: int = DEFAULT_OPENAI_CACHE_MAX_ENTRIES,
        max_bytes: int = DEFAULT_OPENAI_CACHE_MAX_BYTES,
        ttl_seconds: float = 0.0,
        memory_entries: int = DEFAULT_OPENAI_CACHE_MEMORY_ENTRIES,
    ):
        self.path = Path(path) if path is not None else None
        self.max_entries = max(0, int(max_entries))
        self.max_bytes = max(0, int(max_bytes))
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.memory_limit = min(max(0, int(memory_entries)), self.max_entries)
        self._lock = threading.Lock()
        self._memory: OrderedDict[str, tuple[str, int, bytes, float]] = OrderedDict()
        self._memory_bytes = 0
        self._hits = 0
        self._misses = 0
        self._db: sqlite3.Connection | None = None
        if self.path is not None and self.enabled:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self._db = sqlite3.connect(self.path, check_same_thread=False)
            if self.path.exists():
                os.chmod(self.path, 0o600)
            self._db.executescript("""
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                PRAGMA busy_timeout=5000;
                CREATE TABLE IF NOT EXISTS openai_embeddings_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    byte_size INTEGER NOT NULL,
                    vector BLOB NOT NULL,
                    created REAL NOT NULL,
                    last_used REAL NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_openai_cache_last_used
                    ON openai_embeddings_cache(last_used, cache_key);
            """)

    @property
    def enabled(self) -> bool:
        return self.max_entries > 0 and self.max_bytes > 0

    @property
    def is_persistent(self) -> bool:
        return self._db is not None

    def _is_expired(self, created: float, now: float) -> bool:
        return self.ttl_seconds > 0 and (created + self.ttl_seconds) <= now

    def _mem_pop(self, key: str) -> None:
        old = self._memory.pop(key, None)
        if old is not None:
            self._memory_bytes -= len(old[2])

    def _mem_put(self, key: str, model: str, dimension: int, raw: bytes, created: float) -> None:
        if self.memory_limit <= 0 or len(raw) > self.max_bytes:
            return
        self._mem_pop(key)
        self._memory[key] = (model, dimension, raw, created)
        self._memory_bytes += len(raw)
        while len(self._memory) > self.memory_limit or (not self.is_persistent and self._memory_bytes > self.max_bytes):
            _, (_, _, evicted, _) = self._memory.popitem(last=False)
            self._memory_bytes -= len(evicted)

    def get_many(self, keys: list[str], *, model: str, dimension: int) -> dict[str, bytes]:
        if not self.enabled or not keys:
            return {}
        unique_keys = list(dict.fromkeys(keys))
        found: dict[str, bytes] = {}
        missing: list[str] = []
        to_delete: list[str] = []
        now = time.time()

        with self._lock:
            if self._db is None and self.memory_limit <= 0:
                self._misses += len(unique_keys)
                return {}
            for key in unique_keys:
                entry = self._memory.get(key)
                if entry is None:
                    missing.append(key)
                    continue
                e_model, e_dim, raw, created = entry
                if e_model != model or e_dim != dimension or self._is_expired(created, now) or not _validate_vector_bytes(raw, dimension):
                    self._mem_pop(key)
                    missing.append(key)
                    continue
                self._memory.move_to_end(key)
                found[key] = raw

            touch_keys = list(found.keys())
            if self._db is not None and missing:
                # Query in chunks to stay below SQLite's parameter limit.
                for start in range(0, len(missing), 900):
                    chunk = missing[start:start + 900]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = self._db.execute(
                        f"SELECT cache_key, model, dimension, vector, created FROM openai_embeddings_cache "
                        f"WHERE cache_key IN ({placeholders})",
                        chunk,
                    ).fetchall()
                    for row_key, r_model, r_dim, r_blob, r_created in rows:
                        raw = bytes(r_blob) if r_blob is not None else b""
                        if (r_model != model or r_dim != dimension or self._is_expired(r_created, now)
                                or not _validate_vector_bytes(raw, dimension)):
                            to_delete.append(row_key)
                            continue
                        found[row_key] = raw
                        touch_keys.append(row_key)
                        self._mem_put(row_key, r_model, r_dim, raw, r_created)

            if self._db is not None and (to_delete or touch_keys):
                with self._db:
                    if to_delete:
                        unique_del = list(dict.fromkeys(to_delete))
                        for start in range(0, len(unique_del), 900):
                            chunk = unique_del[start:start + 900]
                            placeholders = ",".join("?" for _ in chunk)
                            self._db.execute(
                                f"DELETE FROM openai_embeddings_cache WHERE cache_key IN ({placeholders})",
                                chunk,
                            )
                    if touch_keys:
                        self._db.executemany(
                            "UPDATE openai_embeddings_cache SET last_used=?, hit_count=hit_count+1 WHERE cache_key=?",
                            [(now, key) for key in touch_keys],
                        )

            self._hits += len(found)
            self._misses += len(unique_keys) - len(found)
            return found

    def put_many(self, entries: list[tuple[str, str, int, bytes]]) -> None:
        if not self.enabled or not entries:
            return
        now = time.time()
        valid: list[tuple[str, str, int, bytes]] = []
        for key, model, dimension, raw in entries:
            blob = bytes(raw)
            if len(blob) <= self.max_bytes and _validate_vector_bytes(blob, dimension):
                valid.append((key, model, dimension, blob))
        if not valid:
            return

        with self._lock:
            if self._db is not None:
                with self._db:
                    self._db.executemany(
                        """
                        INSERT INTO openai_embeddings_cache
                            (cache_key, model, dimension, byte_size, vector, created, last_used, hit_count)
                        VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                        ON CONFLICT(cache_key) DO UPDATE SET
                            model=excluded.model,
                            dimension=excluded.dimension,
                            byte_size=excluded.byte_size,
                            vector=excluded.vector,
                            created=excluded.created,
                            last_used=excluded.last_used,
                            hit_count=0
                        """,
                        [(key, model, dim, len(blob), blob, now, now) for key, model, dim, blob in valid],
                    )
                    count, total_bytes = self._db.execute(
                        "SELECT COUNT(*), COALESCE(SUM(byte_size), 0) FROM openai_embeddings_cache"
                    ).fetchone()
                    if count > self.max_entries or total_bytes > self.max_bytes:
                        rows = self._db.execute(
                            "SELECT cache_key, byte_size FROM openai_embeddings_cache "
                            "ORDER BY last_used ASC, cache_key ASC"
                        ).fetchall()
                        evict_keys: list[str] = []
                        for row_key, row_size in rows:
                            if count <= self.max_entries and total_bytes <= self.max_bytes:
                                break
                            evict_keys.append(row_key)
                            count -= 1
                            total_bytes -= row_size
                        if evict_keys:
                            for start in range(0, len(evict_keys), 900):
                                chunk = evict_keys[start:start + 900]
                                placeholders = ",".join("?" for _ in chunk)
                                self._db.execute(
                                    f"DELETE FROM openai_embeddings_cache WHERE cache_key IN ({placeholders})",
                                    chunk,
                                )
                            for row_key in evict_keys:
                                self._mem_pop(row_key)

            for key, model, dim, blob in valid:
                self._mem_put(key, model, dim, blob, now)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            if self._db is not None:
                entries, total_bytes = self._db.execute(
                    "SELECT COUNT(*), COALESCE(SUM(byte_size), 0) FROM openai_embeddings_cache"
                ).fetchone()
            else:
                entries = len(self._memory)
                total_bytes = self._memory_bytes
            return {
                "enabled": self.enabled,
                "persistent": self.is_persistent,
                "entries": int(entries),
                "bytes": int(total_bytes),
                "memory_entries": len(self._memory),
                "max_entries": self.max_entries,
                "max_bytes": self.max_bytes,
                "ttl_seconds": self.ttl_seconds,
                "hits": self._hits,
                "misses": self._misses,
            }

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None


def load_openai_api_key(env_file: Path | None = None, *, environ: dict[str, str] | None = None) -> str | None:
    """Load ONLY OPENAI_API_KEY from environ or a private env file (mode & 0o077 == 0)."""
    env = os.environ if environ is None else environ
    direct = env.get("OPENAI_API_KEY", "").strip()
    if direct:
        return direct
    if env_file is None:
        return None
    try:
        with env_file.open("r", encoding="utf-8") as handle:
            mode = os.fstat(handle.fileno()).st_mode
            if mode & 0o077:
                logger.warning("Refusing to read OpenAI key from non-private env file: %s", env_file)
                return None
            values = dotenv_values(stream=handle)
    except OSError as exc:
        logger.warning("Unable to read OpenAI env file %s: %s", env_file, exc.__class__.__name__)
        return None
    value = (values.get("OPENAI_API_KEY") or "").strip()
    return value or None


def _span_for_char_range(offsets: list[list[int]], start: int, end: int) -> list[int] | None:
    if end <= start:
        return None
    first: int | None = None
    last: int | None = None
    for idx, (s, e) in enumerate(offsets):
        if e > start and s < end:
            if first is None:
                first = idx
            last = idx + 1
    if first is None or last is None:
        return None
    return [first, last]


def resolve_cl100k_spans(offsets: list[list[int]], text: str, sections: dict[str, Any] | None) -> dict[str, Any]:
    total = len(offsets)
    if not sections:
        return {"prefix": None, "title": None, "body": [0, total] if total else None}
    body_start = sections["body_start"]
    title_chars = sections.get("title")
    body = _span_for_char_range(offsets, body_start, len(text))
    prefix = _span_for_char_range(offsets, 0, body_start)
    title = _span_for_char_range(offsets, title_chars[0], title_chars[1]) if title_chars else None
    if body is not None and prefix is not None and prefix[1] > body[0]:
        prefix = [prefix[0], body[0]] if body[0] > prefix[0] else None
    return {"prefix": prefix, "title": title, "body": body}


def _decode_base64_f32(b64: str, expected_dim: int) -> list[float]:
    try:
        raw = base64.b64decode(b64, validate=True)
    except ValueError as exc:
        raise Failure("compute_error", "OpenAI returned invalid base64 embedding data", retryable=True) from exc
    if len(raw) != 4 * expected_dim:
        raise Failure(
            "compute_error",
            f"OpenAI returned {len(raw) // 4} float32 values, expected {expected_dim}",
            retryable=True,
        )
    vec = list(struct.unpack(f"<{expected_dim}f", raw))
    if not all(math.isfinite(v) for v in vec):
        raise Failure("compute_error", "OpenAI returned non-finite embedding values", retryable=True)
    norm = math.sqrt(math.fsum(v * v for v in vec))
    if not math.isfinite(norm) or norm <= 0:
        raise Failure("compute_error", "OpenAI returned a zero-norm embedding", retryable=True)
    if not math.isclose(norm, 1.0, abs_tol=1e-3):
        vec = [v / norm for v in vec]
    return vec


def validate_openai_item(model: str, item: dict[str, Any]) -> str:
    """Validate text-only input and reject white-box options before calling the API."""
    check_openai_capabilities(model, item)
    parts = item.get("parts") or []
    text = "".join(part["text"] for part in parts)
    encoded = text.encode("utf-8")
    if not encoded or len(encoded) > MAX_TEXT_BYTES:
        raise Failure("invalid_input", f"Provide nonempty input with at most {MAX_TEXT_BYTES} UTF-8 bytes")
    return text


@dataclass(frozen=True)
class _PreparedOpenAIItem:
    index: int
    text: str
    token_count: int
    layout_id: str
    resolved_spans: dict[str, Any]
    output_dim: int | None
    cache_key: str
    use_cache: bool


@dataclass
class _InflightSlot:
    event: asyncio.Event = field(default_factory=asyncio.Event)
    vector_bytes: bytes | None = None
    failure: Failure | None = None


class OpenAIEmbeddingClient:
    """Remote OpenAI Embeddings client with local cl100k_base preflight, caching, and privacy-safe errors."""

    def __init__(
        self,
        tokenizer_registry: TokenizerRegistry,
        *,
        env_file: Path | None = None,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        cache: OpenAIEmbeddingCache | None = None,
    ):
        self.tokenizer_registry = tokenizer_registry
        self.env_file = env_file
        self.base_url = base_url.rstrip("/")
        self._explicit_api_key = api_key
        self._cached_api_key: str | None = None
        self._transport = transport
        self._semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
        self.cache = OpenAIEmbeddingCache(None) if cache is None else cache
        self._inflight: dict[str, _InflightSlot] = {}

    def cache_stats(self) -> dict[str, Any]:
        return self.cache.stats()

    def close(self) -> None:
        self.cache.close()

    def _api_key(self) -> str | None:
        if self._explicit_api_key is not None:
            return self._explicit_api_key or None
        key = load_openai_api_key(self.env_file)
        if key:
            self._cached_api_key = key
        return key

    def api_key_configured(self) -> bool:
        return self._api_key() is not None

    def identity(self, model: str) -> dict[str, Any]:
        """Serializable job/response identity. NEVER includes credentials."""
        return {
            "model": model,
            "backend": "openai",
            "api_model": model,
            "base_url": self.base_url,
            "tokenizer": OPENAI_TOKENIZER_ID,
            "model_sha256": None,
            "projector_sha256": None,
        }

    def _layout_namespace(self, model: str) -> str:
        ident = self.identity(model)
        return digest({k: ident[k] for k in ("model", "backend", "api_model", "tokenizer")})

    def inspect_text(self, model: str, text: str, sections: dict[str, Any] | None, *, include_tokens: bool) -> dict[str, Any]:
        spec = MODELS[model]
        tok = self.tokenizer_registry.tokenize(
            OPENAI_TOKENIZER_ID,
            text,
            add_special_tokens=False,
            allow_special_tokens_in_text=False,
            include_tokens=include_tokens,
            include_offsets=True,
            include_bytes=False,
        )
        token_count = tok["token_count"]
        if token_count > spec["max_tokens"]:
            raise Failure(
                "context_exceeded",
                f"Input has {token_count} cl100k_base tokens, maximum {spec['max_tokens']} for {model}",
                count=token_count,
                limit=spec["max_tokens"],
            )
        resolved = resolve_cl100k_spans(tok["offsets"], text, sections)
        layout_id = digest([1, self._layout_namespace(model), tok["token_ids"], resolved])
        result: dict[str, Any] = {
            **self.identity(model),
            "layout_id": layout_id,
            "token_count": token_count,
            "formatted_text": text,
            "resolved_spans": resolved,
            "spans": [{"start": 0, "end": token_count, "modality": "text", "part": 0}] if token_count else [],
            "layers": None,
            "heads": None,
        }
        if include_tokens:
            result["tokens"] = tok["tokens"]
            result["token_ids"] = tok["token_ids"]
        return result

    async def inspect_item(self, model: str, item: dict[str, Any]) -> dict[str, Any]:
        try:
            text = validate_openai_item(model, item)
            return await asyncio.to_thread(
                self.inspect_text,
                model,
                text,
                item.get("sections"),
                include_tokens=bool(item.get("include_tokens")),
            )
        except Failure as exc:
            return {"error": exc.info}

    async def _post_embeddings(self, model: str, texts: list[str], api_key: str, deadline: float) -> list[dict[str, Any]]:
        url = f"{self.base_url}/embeddings"
        payload = {
            "model": model,
            "input": texts,
            "encoding_format": "base64",
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        loop = asyncio.get_running_loop()
        last_failure: Failure | None = None
        async with self._semaphore:
            async with httpx.AsyncClient(transport=self._transport) as client:
                for attempt in range(MAX_RETRIES + 1):
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        raise Failure("deadline_exceeded", "The request exceeded its deadline", retryable=True)
                    timeout = httpx.Timeout(min(60.0, max(1.0, remaining)), connect=min(15.0, max(1.0, remaining)))
                    try:
                        resp = await client.post(url, json=payload, headers=headers, timeout=timeout)
                    except httpx.TimeoutException as exc:
                        last_failure = Failure("upstream_unavailable", "OpenAI embeddings request timed out", retryable=True)
                        if attempt >= MAX_RETRIES:
                            raise last_failure from exc
                    except httpx.HTTPError as exc:
                        last_failure = Failure("upstream_unavailable", "OpenAI embeddings request failed", retryable=True)
                        if attempt >= MAX_RETRIES:
                            raise last_failure from exc
                    else:
                        if resp.is_success:
                            try:
                                body = resp.json()
                                data = body["data"]
                            except (ValueError, KeyError, TypeError) as exc:
                                raise Failure("compute_error", "OpenAI returned invalid embeddings response JSON", retryable=True) from exc
                            if not isinstance(data, list) or len(data) != len(texts):
                                raise Failure("compute_error", "OpenAI returned an unexpected number of embeddings", retryable=True)
                            return data
                        if resp.status_code in (401, 403):
                            raise Failure("upstream_auth_error", "OpenAI API rejected the configured credentials")
                        if resp.status_code == 400:
                            raise Failure("invalid_input", "OpenAI API rejected the embedding input")
                        if resp.status_code == 429:
                            last_failure = Failure("upstream_rate_limited", "OpenAI API rate limit reached", retryable=True)
                        elif 500 <= resp.status_code < 600:
                            last_failure = Failure("upstream_unavailable", f"OpenAI API returned HTTP {resp.status_code}", retryable=True)
                        else:
                            raise Failure("upstream_unavailable", f"OpenAI API returned HTTP {resp.status_code}")
                        if attempt >= MAX_RETRIES:
                            raise last_failure
                        retry_after = 0.0
                        ra = resp.headers.get("retry-after", "")
                        if ra.replace(".", "", 1).isdigit():
                            retry_after = min(5.0, float(ra))
                        delay = max(retry_after, 0.5 * (2 ** attempt))
                        remaining_after = deadline - loop.time()
                        if delay >= remaining_after:
                            raise last_failure
                        await asyncio.sleep(delay)
                        continue

                    delay = 0.5 * (2 ** attempt)
                    if delay >= deadline - loop.time():
                        raise last_failure
                    await asyncio.sleep(delay)
        raise last_failure or Failure("upstream_unavailable", "OpenAI embeddings request failed", retryable=True)

    async def _cache_get_many(self, keys: list[str], *, model: str, dimension: int) -> dict[str, bytes]:
        if not self.cache.enabled or not keys:
            return {}
        if self.cache.is_persistent:
            return await asyncio.to_thread(self.cache.get_many, keys, model=model, dimension=dimension)
        return self.cache.get_many(keys, model=model, dimension=dimension)

    async def _cache_put_many(self, entries: list[tuple[str, str, int, bytes]]) -> None:
        if not self.cache.enabled or not entries:
            return
        if self.cache.is_persistent:
            await asyncio.to_thread(self.cache.put_many, entries)
        else:
            self.cache.put_many(entries)

    def _build_item_result(
        self,
        ident: dict[str, Any],
        entry: _PreparedOpenAIItem,
        raw_f32: bytes,
        *,
        dimension: int,
        cached: bool,
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            **ident,
            "layout_id": entry.layout_id,
            "token_count": entry.token_count,
            "formatted_text": entry.text,
            "resolved_spans": entry.resolved_spans,
            "raw_norm": None,
            "dimension": dimension,
            "encoding": "f32_base64",
            "embedding": base64.b64encode(raw_f32).decode("ascii"),
            "mask_id": None,
            "cached": cached,
        }
        if entry.output_dim is not None:
            result = truncate(result, entry.output_dim)
        return result

    async def embed_items_with_stats(
        self,
        model: str,
        items: list[dict[str, Any]],
        deadline: float,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        results: list[dict[str, Any] | None] = [None] * len(items)
        prepared: list[_PreparedOpenAIItem] = []
        spec = MODELS[model]
        dimension = spec["dimension"]
        ident = self.identity(model)
        empty_stats = {"api_inputs": 0, "cache_hits": 0, "cache_misses": 0}

        for idx, item in enumerate(items):
            try:
                text = validate_openai_item(model, item)
                info = await asyncio.to_thread(self.inspect_text, model, text, item.get("sections"), include_tokens=False)
                use_cache = item.get("use_cache", True) is not False
                prepared.append(_PreparedOpenAIItem(
                    index=idx,
                    text=text,
                    token_count=info["token_count"],
                    layout_id=info["layout_id"],
                    resolved_spans=info["resolved_spans"],
                    output_dim=item.get("output_dim"),
                    cache_key=openai_cache_key(base_url=self.base_url, model=model, text=text),
                    use_cache=use_cache,
                ))
            except Failure as exc:
                results[idx] = {"error": exc.info}

        if not prepared:
            return [r for r in results if r is not None], empty_stats

        api_key = self._api_key()
        if not api_key:
            err = Failure(
                "model_unavailable",
                f"OPENAI_API_KEY is not configured for {model}",
                retryable=False,
            ).info
            for entry in prepared:
                results[entry.index] = {"error": err}
            return [r for r in results if r is not None], empty_stats

        lookup_keys = [entry.cache_key for entry in prepared if entry.use_cache]
        cached_blobs: dict[str, bytes] = {}
        if lookup_keys and self.cache.enabled:
            cached_blobs = await self._cache_get_many(lookup_keys, model=model, dimension=dimension)

        sources: dict[int, tuple[str, Any]] = {}
        fetch_entries: list[tuple[str, str]] = []
        fetch_index: dict[str, int] = {}
        refresh_index: dict[str, int] = {}
        owned_slots: dict[int, tuple[str, _InflightSlot]] = {}
        wait_slots: dict[str, _InflightSlot] = {}
        item_hits = 0
        item_misses = 0

        for entry in prepared:
            if entry.use_cache and entry.cache_key in cached_blobs:
                sources[entry.index] = ("cache", cached_blobs[entry.cache_key])
                item_hits += 1
            elif entry.use_cache and entry.cache_key in fetch_index:
                item_misses += 1
                sources[entry.index] = ("fetch", fetch_index[entry.cache_key])
            elif entry.use_cache and entry.cache_key in self._inflight:
                slot = self._inflight[entry.cache_key]
                wait_slots[entry.cache_key] = slot
                sources[entry.index] = ("wait", slot)
                item_hits += 1
            else:
                item_misses += 1
                index_map = fetch_index if entry.use_cache else refresh_index
                f_idx = index_map.get(entry.cache_key)
                if f_idx is None:
                    f_idx = len(fetch_entries)
                    index_map[entry.cache_key] = f_idx
                    fetch_entries.append((entry.cache_key, entry.text))
                    if entry.cache_key not in self._inflight:
                        slot = _InflightSlot()
                        self._inflight[entry.cache_key] = slot
                        owned_slots[f_idx] = (entry.cache_key, slot)
                sources[entry.index] = ("fetch", f_idx)

        fetched_results: dict[int, tuple[bytes | None, Failure | None]] = {}
        api_inputs_sent = len(fetch_entries)
        if fetch_entries:
            try:
                try:
                    data = await self._post_embeddings(model, [text for _, text in fetch_entries], api_key, deadline)
                except Failure as exc:
                    for f_idx in range(len(fetch_entries)):
                        fetched_results[f_idx] = (None, exc)
                        if f_idx in owned_slots:
                            owned_slots[f_idx][1].failure = exc
                else:
                    by_index: dict[int, dict[str, Any]] = {}
                    for pos, row in enumerate(data):
                        if not isinstance(row, dict):
                            break
                        row_idx = row.get("index", pos)
                        if type(row_idx) is int:
                            by_index[row_idx] = row

                    to_store: list[tuple[str, str, int, bytes]] = []
                    for f_idx, (f_key, _) in enumerate(fetch_entries):
                        row = by_index.get(f_idx)
                        if row is None or not isinstance(row.get("embedding"), str):
                            fail = Failure("compute_error", "OpenAI response missing base64 embedding", retryable=True)
                            fetched_results[f_idx] = (None, fail)
                            if f_idx in owned_slots:
                                owned_slots[f_idx][1].failure = fail
                            continue
                        try:
                            vector = _decode_base64_f32(row["embedding"], dimension)
                            raw_f32 = struct.pack(f"<{dimension}f", *vector)
                        except Failure as exc:
                            fetched_results[f_idx] = (None, exc)
                            if f_idx in owned_slots:
                                owned_slots[f_idx][1].failure = exc
                            continue
                        fetched_results[f_idx] = (raw_f32, None)
                        to_store.append((f_key, model, dimension, raw_f32))
                        if f_idx in owned_slots:
                            owned_slots[f_idx][1].vector_bytes = raw_f32

                    if to_store and self.cache.enabled:
                        await self._cache_put_many(to_store)
            except BaseException:
                interrupted = Failure("upstream_unavailable", "OpenAI embeddings request was interrupted", retryable=True)
                for f_idx, (_, slot) in owned_slots.items():
                    if slot.vector_bytes is None and slot.failure is None:
                        slot.failure = interrupted
                raise
            finally:
                for _, (f_key, slot) in owned_slots.items():
                    if self._inflight.get(f_key) is slot:
                        del self._inflight[f_key]
                    slot.event.set()

        if wait_slots:
            loop = asyncio.get_running_loop()
            for w_key, slot in wait_slots.items():
                if slot.event.is_set():
                    continue
                remaining = deadline - loop.time()
                if remaining <= 0:
                    continue
                try:
                    await asyncio.wait_for(slot.event.wait(), timeout=remaining)
                except TimeoutError:
                    pass

        for entry in prepared:
            kind, payload = sources[entry.index]
            if kind == "cache":
                results[entry.index] = self._build_item_result(ident, entry, payload, dimension=dimension, cached=True)
            elif kind == "wait":
                slot = payload
                if not slot.event.is_set():
                    results[entry.index] = {"error": Failure("deadline_exceeded", "The request exceeded its deadline", retryable=True).info}
                elif slot.failure is not None:
                    results[entry.index] = {"error": slot.failure.info}
                elif slot.vector_bytes is None:
                    results[entry.index] = {"error": Failure("upstream_unavailable", "OpenAI embeddings request failed", retryable=True).info}
                else:
                    results[entry.index] = self._build_item_result(ident, entry, slot.vector_bytes, dimension=dimension, cached=True)
            else:
                raw_f32, fail = fetched_results[payload]
                if fail is not None or raw_f32 is None:
                    err = fail or Failure("upstream_unavailable", "OpenAI embeddings request failed", retryable=True)
                    results[entry.index] = {"error": err.info}
                else:
                    results[entry.index] = self._build_item_result(ident, entry, raw_f32, dimension=dimension, cached=False)

        stats = {
            "api_inputs": api_inputs_sent,
            "cache_hits": item_hits,
            "cache_misses": item_misses,
        }
        return [r for r in results if r is not None], stats

    async def embed_items(self, model: str, items: list[dict[str, Any]], deadline: float) -> list[dict[str, Any]]:
        results, _ = await self.embed_items_with_stats(model, items, deadline)
        return results
