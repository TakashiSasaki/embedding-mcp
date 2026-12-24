"""OpenAI Embeddings API backend with minimal-privilege env loading and offline inspection."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
import logging
import math
import os
from pathlib import Path
import struct
from typing import Any

from dotenv import dotenv_values
import httpx

from contracts import (
    MODELS,
    Failure,
    MAX_TEXT_BYTES,
    digest,
    encode_f32,
)
from similarity import truncate
from tokenizers_engine import TokenizerRegistry

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_TOKENIZER_ID = "cl100k_base"
MAX_RETRIES = 2
MAX_CONCURRENCY = 4
OPENAI_WHITEBOX_OPTIONS = (
    "pool_span",
    "return_token_states_span",
    "attention_stats",
    "span_pairs",
    "span_pairs_granularity",
    "pad_gemm_rows",
    "position_ids",
    "reset_span_positions",
    "pooling_override",
    "layer_probe_layers",
    "return_layer_vectors",
)
logger = logging.getLogger(__name__)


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
    if "sequence_set" in item:
        raise Failure("unsupported_feature", f"{model} does not support sequence sets")
    mask = item.get("mask")
    if mask:
        raise Failure("unsupported_feature", f"{model} does not support attention masks")
    for option in OPENAI_WHITEBOX_OPTIONS:
        if item.get(option):
            raise Failure("unsupported_feature", f"{model} does not support {option}")
    parts = item.get("parts") or []
    for part in parts:
        if part.get("type") != "text":
            raise Failure("unsupported_modality", f"{model} only accepts text input")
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


class OpenAIEmbeddingClient:
    """Remote OpenAI Embeddings client with local cl100k_base preflight and privacy-safe errors."""

    def __init__(
        self,
        tokenizer_registry: TokenizerRegistry,
        *,
        env_file: Path | None = None,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        api_key: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.tokenizer_registry = tokenizer_registry
        self.env_file = env_file
        self.base_url = base_url.rstrip("/")
        self._explicit_api_key = api_key
        self._cached_api_key: str | None = None
        self._transport = transport
        self._semaphore = asyncio.Semaphore(MAX_CONCURRENCY)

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

    async def embed_items(self, model: str, items: list[dict[str, Any]], deadline: float) -> list[dict[str, Any]]:
        results: list[dict[str, Any] | None] = [None] * len(items)
        prepared: list[_PreparedOpenAIItem] = []
        spec = MODELS[model]
        ident = self.identity(model)

        for idx, item in enumerate(items):
            try:
                text = validate_openai_item(model, item)
                info = await asyncio.to_thread(self.inspect_text, model, text, item.get("sections"), include_tokens=False)
                prepared.append(_PreparedOpenAIItem(
                    index=idx,
                    text=text,
                    token_count=info["token_count"],
                    layout_id=info["layout_id"],
                    resolved_spans=info["resolved_spans"],
                    output_dim=item.get("output_dim"),
                ))
            except Failure as exc:
                results[idx] = {"error": exc.info}

        if not prepared:
            return [r for r in results if r is not None]

        api_key = self._api_key()
        if not api_key:
            err = Failure(
                "model_unavailable",
                f"OPENAI_API_KEY is not configured for {model}",
                retryable=False,
            ).info
            for entry in prepared:
                results[entry.index] = {"error": err}
            return [r for r in results if r is not None]

        try:
            data = await self._post_embeddings(model, [entry.text for entry in prepared], api_key, deadline)
        except Failure as exc:
            for entry in prepared:
                results[entry.index] = {"error": exc.info}
            return [r for r in results if r is not None]

        by_index: dict[int, dict[str, Any]] = {}
        for pos, row in enumerate(data):
            if not isinstance(row, dict):
                break
            row_idx = row.get("index", pos)
            if type(row_idx) is int:
                by_index[row_idx] = row

        for pos, entry in enumerate(prepared):
            row = by_index.get(pos)
            if row is None or not isinstance(row.get("embedding"), str):
                results[entry.index] = {"error": Failure("compute_error", "OpenAI response missing base64 embedding", retryable=True).info}
                continue
            try:
                vector = _decode_base64_f32(row["embedding"], spec["dimension"])
                result: dict[str, Any] = {
                    **ident,
                    "layout_id": entry.layout_id,
                    "token_count": entry.token_count,
                    "formatted_text": entry.text,
                    "resolved_spans": entry.resolved_spans,
                    "raw_norm": None,
                    "dimension": spec["dimension"],
                    "encoding": "f32_base64",
                    "embedding": encode_f32(vector),
                    "mask_id": None,
                }
                if entry.output_dim is not None:
                    result = truncate(result, entry.output_dim)
                results[entry.index] = result
            except Failure as exc:
                results[entry.index] = {"error": exc.info}

        return [r for r in results if r is not None]
