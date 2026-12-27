import argparse
import asyncio
from contextlib import contextmanager
import fcntl
import hashlib
import hmac
import json
import logging
import math
import os
from pathlib import Path
import re
import secrets
import signal
import time
from typing import Annotated, Any, Literal, get_args
from urllib.parse import urlencode
from uuid import uuid4

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.fastmcp.utilities.func_metadata import FuncMetadata
from mcp.server.transport_security import TransportSecurityMiddleware, TransportSecuritySettings
from mcp.types import CallToolRequest, CallToolResult, ServerResult, TextContent, ToolAnnotations
from pydantic import Field, StrictBool, StrictInt
from starlette.datastructures import Headers
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route
import uvicorn

from contracts import (
    AttentionMask, BatchItem, ComparisonInputs, EmbeddingItem, Failure, Input, LOCAL_MODEL_IDS, NamedMask, ROOT, Span, SpanPairs, SyncItem,
    TextInput, LABELS, MAX_COMPARE_ITEMS, MAX_DETOKENIZE_IDS, MAX_OUTPUT_DIMS, MAX_TOKENIZER_COMPARE,
    MAX_TOKENIZER_TEXTS, MAX_VOCAB_ITEMS, OUTPUT_DIM, OUTPUT_DIMS,
    canonical, check_count, digest, encode_f32, experiment_items, is_openai_model, normalized_item, render_embedding,
    ENCODINGS, FULL_ATTENTION_LAYERS, GRANULARITY, JOB_ID, MAX_BATCH, MAX_HEAD_SCALES,
    MAX_JOB, MAX_JOB_BYTES, MAX_MEDIA_BASE64, MAX_PAGE, MAX_TEXT_BYTES, MAX_SET_INPUTS, MAX_RULES,
    MAX_ASYNC_SWEEP, MAX_SPAN_PAIRS, MAX_STATE_ROWS, MAX_SWEEP, MIME_TYPES, MODEL_IDS, MODELS, POOLING,
    POSITIONS, PRESETS, PROBE_LAYERS, REFERENCES, TIME_BUDGET, TOKENIZER_ALGORITHMS, TOKENIZER_FAMILIES,
    TOKENIZER_IDS, TOKENIZER_TEXT, TOKEN_ID, VOCAB_MATCH_MODES,
)
from limits import check_arguments, protect_schema
from openai_embeddings import (
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_CACHE_MAX_BYTES,
    DEFAULT_OPENAI_CACHE_MAX_ENTRIES,
    OPENAI_TOKENIZER_ID,
    OpenAIEmbeddingCache,
    OpenAIEmbeddingClient,
    validate_openai_item,
)
from runtime import CallTimings, DEFAULT_SYNC_TIMEOUT, Scheduler, Worker, asset_entry, current_call_timings
import sequence_sets as seq
from similarity import compare
from text_tasks import task_capabilities
from storage import Storage, validate_media
from sweeps import DEFAULT_SWEEP_TTL, Sweep
from tokenizers_engine import TOKENIZER_SPECS, TokenizerRegistry

PUBLIC_HOST = "embedding-mcp.moukaeritai.work"
SERVICE_VERSION = "0.10.0"
CADDY_REQUEST_ID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
JOB_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")
VALID_ENCODINGS = ("float", "f32_base64")
DEFAULT_DOWNLOAD_TTL = 900
MAX_DOWNLOAD_TTL = 3600
logger = logging.getLogger(__name__)


def sign_download(secret_key, job_id, encoding, expires_at):
    payload = f"{job_id}:{encoding}:{expires_at}".encode("ascii")
    return hmac.new(secret_key, payload, hashlib.sha256).hexdigest()


def verify_download(secret_key, job_id, encoding, expires_raw, signature, *, now=None):
    if not JOB_ID_PATTERN.fullmatch(job_id) or encoding not in VALID_ENCODINGS:
        return False
    if not expires_raw or not expires_raw.isascii() or not expires_raw.isdigit():
        return False
    if not signature or not re.fullmatch(r"[a-f0-9]{64}", signature):
        return False
    expires_at = int(expires_raw)
    current = int(time.time()) if now is None else int(now)
    if expires_at < current:
        return False
    expected = sign_download(secret_key, job_id, encoding, expires_at)
    return hmac.compare_digest(signature, expected)

READ = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
WRITE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False)
START = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
CANCEL = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False)


def error_result(info):
    return CallToolResult(isError=True, content=[TextContent(type="text", text=canonical(info))],
                          structuredContent={"error": info})


def fail_tool(info):
    raise ToolError(canonical(info))


def call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except Failure as exc:
        fail_tool(exc.info)


def checked(result):
    if "error" in result:
        fail_tool(result["error"])
    return result


class StaticBearer:
    def __init__(self, app, token):
        self.app = app
        self.expected = b"Bearer " + token

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and scope["path"] == "/mcp":
            values = Headers(scope=scope).getlist("authorization")
            if len(values) != 1 or not hmac.compare_digest(values[0].encode("latin-1"), self.expected):
                response = JSONResponse({"error": "Bearer token required"}, 401, {"WWW-Authenticate": "Bearer"})
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


def token_from_file(path):
    if path is None:
        return None
    with path.open("rb") as stream:
        if os.fstat(stream.fileno()).st_mode & 0o077:
            raise ValueError("The bearer token file must be private to the service user")
        token = stream.read(513).rstrip(b"\r\n")
    if not re.fullmatch(rb"[A-Za-z0-9._~+/-]{16,500}={0,2}", token):
        raise ValueError("The bearer token file must contain one token")
    return token


def version(worker_version):
    return f"{SERVICE_VERSION}+{worker_version.split('+', 1)[1]}"


class TextArguments(FuncMetadata):
    """Preserve JSON-RPC types. Raw code like '{"text":"example"}' must stay text."""

    def pre_parse_json(self, data):
        # FastMCP 1.30 otherwise decodes JSON-looking strings in union fields a
        # second time. Also reject misspelled experiment options before inference.
        unknown = data.keys() - self.arg_model.model_fields.keys()
        if unknown:
            if unknown & {"task", "title", "text"}:
                raise ValueError("Unexpected argument. Put text, task and title inside the input object.")
            raise ValueError("Unexpected argument. Use the tool's declared parameters.")
        return data


def compact_tool_text(name, arguments, result):
    """Keep both MCP representations, omitting pretty-print whitespace on compact reads."""
    if result.isError or result.structuredContent is None or len(result.content) != 1:
        return
    if ("count_warnings" in result.structuredContent or
            name in ("compare_texts", "list_models", "inspect_sequence_set", "embed_sequence_set", "embedding_job_results",
                     "list_tokenizers", "tokenize", "detokenize", "compare_tokenizers", "inspect_vocab")):
        compact = True
    elif name == "embed_mask_sweep":
        compact = (arguments.get("return_vectors") is False and
                   arguments.get("span_pairs_granularity") in ("layer", "summary"))
    elif name == "get_mask_sweep_job":
        compact = arguments.get("include_resolved_spans") is False and "native_summary" in result.structuredContent
    else:
        return
    if compact and result.content[0].type == "text":
        result.content[0].text = json.dumps(result.structuredContent, ensure_ascii=False, separators=(",", ":"))


ERROR_CODE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def safe_error_code(value):
    return value if isinstance(value, str) and ERROR_CODE.fullmatch(value) else None


def extract_error_code(result):
    """Return a privacy-safe error code or fixed category without logging input text."""
    if result.structuredContent is not None:
        err = result.structuredContent.get("error")
        if isinstance(err, dict):
            code = safe_error_code(err.get("code"))
            if code:
                return code
    if result.content and result.content[0].type == "text":
        text = result.content[0].text
        for candidate in (text, text.split(": ", 1)[1] if ": " in text else ""):
            if not candidate.startswith("{"):
                continue
            try:
                payload = json.loads(candidate)
            except ValueError:
                continue
            if isinstance(payload, dict):
                code = safe_error_code(payload.get("code"))
                if code:
                    return code
        if "Unexpected argument." in text:
            return "unexpected_argument"
        if "validation error" in text.lower():
            return "validation_error"
    return "tool_error"


def log_tool_calls(mcp):
    # Observe the pinned SDK's final tool result, including validation failures.
    server = mcp._mcp_server
    dispatch = server.request_handlers[CallToolRequest]
    tool_parameters = {tool.name: tool.parameters.get("properties", {}) for tool in mcp._tool_manager.list_tools()}

    async def logged(request):
        start = time.monotonic()
        http_request = server.request_context.request
        header = http_request.headers.get("X-Embedding-Caddy-Request-ID", "") if isinstance(http_request, Request) else ""
        caddy_id = header if CADDY_REQUEST_ID.fullmatch(header) else None
        name = request.params.name
        event = {
            "request_id": caddy_id or str(uuid4()),
            "ingress": "caddy" if caddy_id else "loopback",
            "tool": name if name in tool_parameters else "unknown",
            "outcome": "rpc_error",
            "is_error": None,
        }
        model = (request.params.arguments or {}).get("model")
        if "model" in tool_parameters.get(name, {}) and isinstance(model, str) and model in MODELS:
            event["model"] = model
        tokenizer = (request.params.arguments or {}).get("tokenizer")
        if "tokenizer" in tool_parameters.get(name, {}) and isinstance(tokenizer, str) and tokenizer in TOKENIZER_SPECS:
            event["tokenizer"] = tokenizer
        timings = CallTimings()
        token = current_call_timings.set(timings)
        try:
            notices = []
            try:
                notices = check_arguments(name, request.params.arguments or {})
            except Failure as exc:
                response = ServerResult(error_result(exc.info))
            else:
                response = await dispatch(request)
            result = response.root
            if isinstance(result, CallToolResult):
                if notices and not result.isError and result.structuredContent is not None:
                    result.structuredContent["count_warnings"] = notices
                compact_tool_text(name, request.params.arguments or {}, result)
                event["is_error"] = result.isError
                event["outcome"] = "tool_error" if result.isError else "ok"
                if result.isError:
                    event["error_code"] = extract_error_code(result)
                if name in ("embed_batch", "embed_mask_sweep", "get_mask_sweep_job", "embedding_job_results") and result.structuredContent is not None:
                    items = result.structuredContent.get("items")
                    if isinstance(items, list):
                        event["items"] = len(items)
                        item_codes = {}
                        for item in items:
                            if isinstance(item, dict) and "error" in item:
                                err = item.get("error")
                                code = safe_error_code(err.get("code")) if isinstance(err, dict) else None
                                key = code or "unknown"
                                item_codes[key] = item_codes.get(key, 0) + 1
                        event["item_errors"] = sum(item_codes.values())
                        if event["item_errors"]:
                            event["item_error_codes"] = item_codes
                            if not result.isError:
                                event["outcome"] = "item_errors"
            else:
                event["outcome"] = "accepted"
            return response
        except asyncio.CancelledError:
            event["outcome"] = "cancelled"
            raise
        finally:
            current_call_timings.reset(token)
            end = time.monotonic()
            event["duration_ms"] = round((end - start) * 1000, 3)
            event.update(timings.log_fields(end))
            logger.info("mcp_tool_call %s", canonical(event))

    server.request_handlers[CallToolRequest] = logged


def create_app(scheduler, port, token, download_key=None):
    worker, store = scheduler.worker, scheduler.storage
    signing_key = secrets.token_bytes(32) if download_key is None else download_key
    security = TransportSecuritySettings(
        allowed_hosts=[f"127.0.0.1:{port}", f"localhost:{port}", PUBLIC_HOST],
        allowed_origins=[f"http://127.0.0.1:{port}", f"http://localhost:{port}", f"https://{PUBLIC_HOST}"],
    )
    mcp = FastMCP(
        "CPU Embedding Experiments",
        instructions=(
            "Use model ID embeddinggemma2 for EmbeddingGemma 2. See list_models for all current IDs. "
            "For text use a raw string or {text,task,title}. See list_models for exact task presets and MRL dimensions. "
            "Use compare_texts for queries x documents or texts plus labels, with optional output_dims.  "
            "Compare named masks with embed_mask_sweep. Use start_mask_sweep_job for long sweeps. "
            "For compact results use return_vectors=false and span_pairs_granularity=summary with span_pairs. "
            "Use mask.head_scales with layers and heads for pre-projection ablation. "
            "Use prefix, title, body, match_text or char_span. Inspect token positions before using raw ranges. "
            "For independent means use embed_set. For one packed text forward use inspect_sequence_set and "
            "embed_sequence_set with embeddinggemma2. Supply expected counts to detect client-side truncation. "
            "Register media before passing its ID. Use durable jobs for hundreds of inputs, "
            "and prefer embedding_job_download_url for bulk retrieval outside LLM context. "
            "For standalone tokenizer experiments across widely used LLMs and encoders without loading GGUF weights, "
            "call list_tokenizers, tokenize, detokenize, compare_tokenizers, and inspect_vocab. "
            "OpenAI embeddings are cached automatically by model, endpoint, and formatted input; pass use_cache=false to bypass and refresh."
        ),
        stateless_http=True, json_response=True, max_request_body_size=8 * 1024 * 1024,
        transport_security=security,
    )
    # FastMCP 1.30 forwards its low-level Server version in the MCP handshake.
    mcp._mcp_server.version = version(worker.version)
    media_validation = asyncio.Semaphore(1)
    tokenizer_registry = TokenizerRegistry(getattr(worker, "assets", ROOT / ".assets"))
    openai_client = getattr(scheduler, "openai_client", None)
    if openai_client is None:
        openai_client = OpenAIEmbeddingClient(tokenizer_registry)

    @mcp.tool(annotations=READ)
    def list_models() -> dict[str, Any]:
        """List local CPU models and OpenAI API embedding models with text_experiments, task templates, MRL dimensions and capabilities."""
        models = []
        for model, spec in MODELS.items():
            if is_openai_model(model):
                configured = openai_client.api_key_configured()
                models.append({
                    "id": model,
                    **spec,
                    "backend": "openai",
                    "api_key_configured": configured,
                    "model_sha256": None,
                    "projector_sha256": None,
                    "modalities": ["text"],
                    "weights_present": configured,
                    "projector_present": None,
                    "attention_rules": None,
                    "text_experiments": {
                        **task_capabilities(model),
                        "max_rules": 0,
                        "expected_rule_count": False,
                        "embed_set": {"max_inputs": MAX_BATCH, "max_chunked_inputs": MAX_SET_INPUTS,
                                      "allow_chunking": True, "expected_input_count": True},
                        "sequence_sets": None,
                        "compare_texts": True,
                        "max_compare_items": MAX_COMPARE_ITEMS,
                        "comparison_modes": ["symmetric", "asymmetric"],
                        "output_dim": True,
                        "output_dims": True,
                        "max_output_dims": MAX_OUTPUT_DIMS,
                        "max_sweep": 0,
                        "max_async_sweep": 0,
                        "attention_stats": False,
                        "head_scales": False,
                        "layer_probes": False,
                        "position_ids": False,
                        "tokenizer": OPENAI_TOKENIZER_ID,
                        "inspect_offline": True,
                        "cache_enabled": openai_client.cache.enabled,
                    },
                })
                continue
            media = model == "embeddinggemma2"
            models.append({
                "id": model, **spec, "backend": "local_llama_cpp", "api_key_configured": None,
                "model_sha256": asset_entry(model)["sha256"],
                "projector_sha256": asset_entry("embeddinggemma2-media")["sha256"] if media else None,
                "modalities": ["text", "image", "audio", "video"] if media else ["text"],
                "weights_present": (worker.assets / asset_entry(model)["path"]).is_file(),
                "projector_present": (worker.assets / asset_entry("embeddinggemma2-media")["path"]).is_file() if media else None,
                "attention_rules": {"actions": ["allow", "block", "bias"], "scopes": ["layer", "query_head"],
                                    "text_presets": list(get_args(PRESETS))},
                "text_experiments": {**task_capabilities(model),
                                     "max_rules": MAX_RULES, "expected_rule_count": True,
                                     "embed_set": {"max_inputs": MAX_BATCH, "max_chunked_inputs": MAX_SET_INPUTS,
                                                   "allow_chunking": True, "expected_input_count": True},
                                     "sequence_sets": seq.capabilities() if model == seq.MODEL else None,
                                     "compare_texts": True, "max_compare_items": MAX_COMPARE_ITEMS,
                                     "comparison_modes": ["symmetric", "asymmetric"], "output_dim": True,
                                     "output_dims": True, "max_output_dims": MAX_OUTPUT_DIMS,
                                     "max_sweep": MAX_SWEEP, "max_state_rows_per_request": MAX_STATE_ROWS,
                                     "state_encoding": "f32_base64", "span_pooling": "mean", "attention_stats": True,
                                     "max_async_sweep": MAX_ASYNC_SWEEP, "max_span_pairs": MAX_SPAN_PAIRS,
                                     "span_pairs_granularity": list(get_args(GRANULARITY)),
                                     "full_attention_layers": FULL_ATTENTION_LAYERS.get(model),
                                     "head_scales": True, "max_head_scales": MAX_HEAD_SCALES,
                                     "allow_empty_row": True, "diagonal": True, "invert": True,
                                     "special": ["bos", "eos"], "special_requires_boundary": True,
                                     "apply_mask_to_refs": True, "reference_masks_require_no_rules": True,
                                     "native_summary": True, "include_resolved_spans": True,
                                     "max_compact_page": MAX_ASYNC_SWEEP, "max_page": MAX_PAGE,
                                     "pad_gemm_rows": model == "embeddinggemma2", "threads": worker.threads,
                                     "max_reference_texts": MAX_BATCH, "pooling_override": list(get_args(POOLING)),
                                     "position_ids": model in ("embeddinggemma2", "qwen3"), "layer_probes": True,
                                     "span_selectors": ["token_range", "match_text", "char_span", "named"]},
            })
        return {"models": models}

    @mcp.tool(annotations=READ)
    def runtime_status() -> dict[str, Any]:
        """Read memory availability, the worker profile and PID, last unload reason, and queue state."""
        return scheduler.status()

    @mcp.tool(annotations=READ)
    async def inspect_input(model: MODEL_IDS, input: Input, include_tokens: StrictBool = False) -> dict[str, Any]:
        """Inspect formatted_text, resolved_spans (prefix/title/body) and layout_id. include_tokens shows token IDs including controls."""
        item = call(normalized_item, model, input)
        if include_tokens:
            item["include_tokens"] = True
        return checked((await scheduler.interactive(model, [item], inspect=True))[0])

    @mcp.tool(annotations=READ)
    async def embed(model: MODEL_IDS, input: Input, mask: AttentionMask | None = None,
                    encoding: ENCODINGS = "float", pool_span: Span | None = None,
                    return_token_states_span: Span | None = None, attention_stats: StrictBool = False,
                    span_pairs: SpanPairs | None = None, position_ids: POSITIONS | None = None,
                    reset_span_positions: Span | None = None, pooling_override: POOLING | None = None,
                    layer_probe_layers: PROBE_LAYERS | None = None,
                    return_layer_vectors: StrictBool = False, span_pairs_granularity: GRANULARITY = "head",
                    pad_gemm_rows: StrictBool = False, output_dim: OUTPUT_DIM | None = None,
                    use_cache: StrictBool = True) -> dict[str, Any]:
        """Embed raw text or {text,task,title}. output_dim slices the leading coordinates before L2 normalization. Use named spans in pool_span, span_pairs or masks. attention_stats adds per-head observations. OpenAI models reuse cached full-width vectors unless use_cache=false."""
        items = call(experiment_items, model, [input], mask=mask, output_dim=output_dim, use_cache=use_cache,
                     pool_span=pool_span, return_token_states_span=return_token_states_span,
                     attention_stats=attention_stats, span_pairs=span_pairs, position_ids=position_ids,
                     reset_span_positions=reset_span_positions, pooling_override=pooling_override,
                     layer_probe_layers=layer_probe_layers, return_layer_vectors=return_layer_vectors,
                     span_pairs_granularity=span_pairs_granularity, pad_gemm_rows=pad_gemm_rows)
        result = checked((await scheduler.interactive(model, items))[0])
        return render_embedding(result, encoding)

    @mcp.tool(annotations=READ)
    async def embed_batch(model: MODEL_IDS, inputs: Annotated[list[SyncItem], Field(min_length=1, max_length=MAX_BATCH)],
                          mask: AttentionMask | None = None, encoding: ENCODINGS = "float", pool_span: Span | None = None,
                          return_token_states_span: Span | None = None, attention_stats: StrictBool = False,
                          span_pairs: SpanPairs | None = None, position_ids: POSITIONS | None = None,
                          reset_span_positions: Span | None = None, pooling_override: POOLING | None = None,
                          layer_probe_layers: PROBE_LAYERS | None = None,
                          return_layer_vectors: StrictBool = False, span_pairs_granularity: GRANULARITY = "head",
                          pad_gemm_rows: StrictBool = False, output_dim: OUTPUT_DIM | None = None,
                          use_cache: StrictBool = True) -> dict[str, Any]:
        """Embed up to 16 inputs, optionally truncated to output_dim. Use {input, mask, ...} for per-item overrides. Check item errors. OpenAI models reuse cached vectors unless use_cache=false."""
        items = call(experiment_items, model, inputs, mask=mask, output_dim=output_dim, use_cache=use_cache,
                     pool_span=pool_span, return_token_states_span=return_token_states_span,
                     attention_stats=attention_stats, span_pairs=span_pairs, position_ids=position_ids,
                     reset_span_positions=reset_span_positions, pooling_override=pooling_override,
                     layer_probe_layers=layer_probe_layers, return_layer_vectors=return_layer_vectors,
                     span_pairs_granularity=span_pairs_granularity, pad_gemm_rows=pad_gemm_rows)
        results = await scheduler.interactive(model, items)
        return {"items": [{"index": i, **render_embedding(item, encoding)} for i, item in enumerate(results)]}

    @mcp.tool(annotations=READ)
    async def compare_texts(
        model: MODEL_IDS, queries: ComparisonInputs | None = None, documents: ComparisonInputs | None = None,
        texts: ComparisonInputs | None = None, labels: LABELS | None = None, output_dims: OUTPUT_DIMS | None = None,
        return_vectors: StrictBool = False, mask: AttentionMask | None = None,
        pool_span: Span | None = None, pooling_override: POOLING | None = None, attention_stats: StrictBool = False,
        span_pairs: SpanPairs | None = None, span_pairs_granularity: GRANULARITY = "head",
        position_ids: POSITIONS | None = None, reset_span_positions: Span | None = None,
        pad_gemm_rows: StrictBool = False, use_cache: StrictBool = True,
    ) -> dict[str, Any]:
        """Compare queries x documents (0-based rankings and top1_margin) OR texts (optional labels). Up to 32 total. Raw strings have no prefix. Use {text,task,title} or {input,mask,...}. results contains a cosine similarity_matrix per dimension, without vectors by default. OpenAI models reuse cached vectors unless use_cache=false."""
        try:
            return await compare(scheduler, model, queries=queries, documents=documents, texts=texts,
                                 labels=labels, output_dims=output_dims, return_vectors=return_vectors, mask=mask,
                                 pool_span=pool_span, pooling_override=pooling_override, attention_stats=attention_stats,
                                 span_pairs=span_pairs, span_pairs_granularity=span_pairs_granularity,
                                 position_ids=position_ids, reset_span_positions=reset_span_positions,
                                 pad_gemm_rows=pad_gemm_rows, use_cache=use_cache)
        except Failure as exc:
            fail_tool(exc.info)

    def register_sweep(background):
        limit = MAX_ASYNC_SWEEP if background else MAX_SWEEP
        description = (
            "Start one in-memory text sweep. Poll get_mask_sweep_job. Results expire and do not survive restart."
            if background else "Compare named masks on one text. Inspect partial and remaining_indices on timeout."
        )

        @mcp.tool(name="start_mask_sweep_job" if background else "embed_mask_sweep",
                  annotations=START if background else READ,
                  description=description + " Accepts raw or {text,task,title} input and references. output_dim applies to all. "
                  "Use return_vectors=false for cos_vs_native and cos_vs_refs. "
                  "Set apply_mask_to_refs for symmetric preset comparisons without rules or layout_id.")
        async def sweep(
            model: LOCAL_MODEL_IDS, input: TextInput,
            masks: Annotated[list[NamedMask], Field(min_length=1, max_length=limit)],
            encoding: ENCODINGS = "float", pool_span: Span | None = None,
            return_token_states_span: Span | None = None, attention_stats: StrictBool = False,
            span_pairs: SpanPairs | None = None, position_ids: POSITIONS | None = None,
            reset_span_positions: Span | None = None, pooling_override: POOLING | None = None,
            layer_probe_layers: PROBE_LAYERS | None = None, return_layer_vectors: StrictBool = False,
            time_budget_sec: TIME_BUDGET | None = None, return_vectors: StrictBool = True,
            reference_texts: REFERENCES | None = None, span_pairs_granularity: GRANULARITY = "head",
            apply_mask_to_refs: StrictBool = False, pad_gemm_rows: StrictBool = False, output_dim: OUTPUT_DIM | None = None,
        ) -> dict[str, Any]:
            if is_openai_model(model):
                fail_tool(Failure("unsupported_feature", f"{model} does not support mask sweeps").info)
            inputs = [EmbeddingItem(input=input, mask=entry.mask) for entry in masks]
            items = call(experiment_items, model, inputs, output_dim=output_dim,
                         pool_span=pool_span, return_token_states_span=return_token_states_span,
                         attention_stats=attention_stats, span_pairs=span_pairs, position_ids=position_ids,
                         reset_span_positions=reset_span_positions, pooling_override=pooling_override,
                         layer_probe_layers=layer_probe_layers, return_layer_vectors=return_layer_vectors,
                         span_pairs_granularity=span_pairs_granularity, pad_gemm_rows=pad_gemm_rows)
            plan = call(Sweep, model, [entry.name for entry in masks], items, encoding, time_budget_sec,
                        return_vectors, reference_texts, apply_mask_to_refs)
            if background:
                return call(scheduler.sweeps.start, scheduler, plan)
            try:
                return await plan.synchronous(scheduler)
            except Failure as exc:
                fail_tool(exc.info)

    register_sweep(False)
    register_sweep(True)

    @mcp.tool(annotations=READ)
    def get_mask_sweep_job(job_id: JOB_ID, offset: Annotated[StrictInt, Field(ge=0, le=MAX_ASYNC_SWEEP)] = 0,
                           limit: Annotated[StrictInt, Field(ge=1, le=MAX_ASYNC_SWEEP)] = 16,
                           include_resolved_spans: StrictBool = True) -> dict[str, Any]:
        """Poll next_offset until null. Limit 32, or 128 for return_vectors=false with include_resolved_spans=false. Compact jobs include native_summary when ready. Check item errors."""
        return call(scheduler.sweeps.get, job_id, offset, limit, include_resolved_spans)

    @mcp.tool(annotations=READ)
    async def embed_set(
        model: MODEL_IDS,
        inputs: Annotated[list[Annotated[str, Field(min_length=1, max_length=MAX_TEXT_BYTES)]],
                          Field(min_length=1, max_length=MAX_SET_INPUTS)],
        encoding: ENCODINGS = "float",
        allow_chunking: StrictBool = False,
        expected_input_count: Annotated[StrictInt, Field(ge=1)] | None = None,
        use_cache: StrictBool = True,
    ) -> dict[str, Any]:
        """Independent L2-normalized mean of unique texts. Limit 16 inputs, or 256 with allow_chunking. Set expected_input_count before deduplication to detect truncation. OpenAI models reuse cached vectors unless use_cache=false."""
        call(check_count, "inputs", len(inputs), MAX_SET_INPUTS if allow_chunking else MAX_BATCH, expected_input_count)
        members = sorted(set(inputs))
        items = [call(normalized_item, model, member) for member in members]
        if is_openai_model(model) and not use_cache:
            for item in items:
                item["use_cache"] = False
        deadline = asyncio.get_running_loop().time() + scheduler.sync_timeout
        vectors = []
        cache_hits = 0
        for i in range(0, len(items), MAX_BATCH):
            results = await scheduler.interactive(model, items[i:i + MAX_BATCH], deadline=deadline)
            for r in results:
                resolved = checked(r)
                if resolved.get("cached") is True:
                    cache_hits += 1
                vectors.append(render_embedding(resolved, "float")["embedding"])
        # Use all unit vectors once, without renormalizing individual chunks.
        mean = [math.fsum(values) / len(vectors) for values in zip(*vectors, strict=True)]
        norm = math.sqrt(math.fsum(value * value for value in mean))
        if norm == 0:
            fail_tool(Failure("compute_error", "The mean embedding has zero norm").info)
        vector = [value / norm for value in mean]
        identity = openai_client.identity(model) if is_openai_model(model) else worker.identity(model, False)
        extra = ({"cache_hits": cache_hits, "api_inference_count": len(members) - cache_hits}
                 if is_openai_model(model) else {})
        return render_embedding({
            **identity,
            "aggregation": "mean_l2", "member_count": len(members), "set_id": digest(members),
            "input_count": len(inputs), "chunk_count": math.ceil(len(members) / MAX_BATCH),
            "inference_count": len(members),
            **extra,
            "dimension": len(vector), "encoding": "f32_base64", "embedding": encode_f32(vector),
        }, encoding)

    def register_sequences(inspect):
        description = ("Inspect tokens, per-component spans, reset positions and groups without inference."
                       if inspect else "One forward over a set of ordered sequences. Returns 768-d projected pools "
                       "and optional 512-d block probes. Use same_parent to share all but the last component.")

        @mcp.tool(name="inspect_sequence_set" if inspect else "embed_sequence_set", annotations=READ,
                  description=description + " Text only. 256 inputs and 2,048 total tokens including BOS/EOS. "
                  "Components are literal strings. Indices in probes refer to the original input. Closed by default.")
        async def sequence_set(
            model: Literal["embeddinggemma2"], sequences: seq.SEQUENCES,
            serialization: seq.SERIALIZATION = "posix_absolute", deduplicate: Literal["exact_sequence"] = "exact_sequence",
            canonicalize: StrictBool = True, position_mode: Literal["reset_per_sequence"] = "reset_per_sequence",
            attention: seq.SequenceAttention | None = None, expected_sequence_count: seq.EXPECTED | None = None,
            include_independent_components: StrictBool = False, pooling: seq.POOLS | None = None,
            return_sequence_vectors: StrictBool = False, return_component_vectors: seq.COMPONENTS = "none",
            probes: seq.PROBES | None = None, encoding: ENCODINGS = "f32_base64",
        ) -> dict[str, Any]:
            spec = seq.SequenceSet(
                sequences=sequences, serialization=serialization, deduplicate=deduplicate, canonicalize=canonicalize,
                position_mode=position_mode, attention=attention or seq.SequenceAttention(),
                expected_sequence_count=expected_sequence_count, include_independent_components=include_independent_components,
                pooling=pooling or ["unit_sequence_mean"], probes=probes or [],
                return_sequence_vectors=return_sequence_vectors, return_component_vectors=return_component_vectors)
            result = (await scheduler.interactive(model, [{"sequence_set": spec.model_dump()}], inspect=inspect))[0]
            if "error" in result:
                return error_result(result["error"])
            return result if inspect else render_embedding(result, encoding)

    register_sequences(True)
    register_sequences(False)

    @mcp.tool(annotations=WRITE)
    def submit_embedding_job(
        model: MODEL_IDS,
        inputs: Annotated[list[BatchItem | seq.SequenceSet], Field(min_length=1, max_length=MAX_JOB)],
        idempotency_key: Annotated[str, Field(pattern=r"^[A-Za-z0-9._:-]{1,128}$")],
        encoding: ENCODINGS = "f32_base64",
        use_cache: StrictBool = True,
    ) -> dict[str, Any]:
        """Persist up to 1,000 items including embeddinggemma2 sequence sets and probes. Replay the same key and input to recover the job ID. OpenAI models reuse cached vectors unless use_cache=false."""
        has_sets = any(isinstance(item, seq.SequenceSet) for item in inputs)
        if has_sets and model != seq.MODEL:
            fail_tool(Failure("invalid_input", "Sequence sets require embeddinggemma2").info)
        call(seq.validate_job_size, inputs)
        items = [{"sequence_set": item.model_dump()} if isinstance(item, seq.SequenceSet)
                 else call(normalized_item, model, item) for item in inputs]
        if len(canonical(items).encode()) > MAX_JOB_BYTES:
            fail_tool(Failure("invalid_input", "A job accepts up to 4 MiB of serialized inputs").info)
        if is_openai_model(model):
            for entry in items:
                call(validate_openai_item, model, entry)
                if not use_cache:
                    entry["use_cache"] = False
            identity = openai_client.identity(model)
        else:
            media = model == "embeddinggemma2" and any(part["type"] != "text" for item in items for part in item.get("parts", []))
            if media and has_sets:
                fail_tool(Failure("unsupported_modality", "A sequence set job accepts text only").info)
            identity = worker.identity(model, media)
        result = call(store.submit, idempotency_key, model, identity, items, encoding)
        scheduler.wake.set()
        return result

    @mcp.tool(annotations=READ)
    def embedding_job_status(job_id: JOB_ID) -> dict[str, Any]:
        """Read persisted progress, job identity, and expiry."""
        return call(store.status, job_id)

    @mcp.tool(annotations=READ)
    def embedding_job_results(job_id: JOB_ID, cursor: Annotated[str, Field(max_length=45)] | None = None,
                              limit: Annotated[int, Field(ge=1, le=MAX_PAGE)] = 16) -> dict[str, Any]:
        """Read an ordered page of completed items. Replay the same cursor to recover a page. For bulk downloads, prefer embedding_job_download_url."""
        return call(store.page, job_id, cursor, limit)

    @mcp.tool(annotations=READ)
    def embedding_job_download_url(
        job_id: JOB_ID,
        encoding: ENCODINGS | None = None,
        expires_seconds: Annotated[StrictInt, Field(ge=60, le=MAX_DOWNLOAD_TTL)] = DEFAULT_DOWNLOAD_TTL,
    ) -> dict[str, Any]:
        """Issue a short-lived signed HTTPS URL streaming completed job items as JSONL so clients can fetch bulk results outside LLM context."""
        status = call(store.status, job_id)
        chosen = encoding or status["encoding"]
        expires_at = int(time.time()) + int(expires_seconds)
        sig = sign_download(signing_key, job_id, chosen, expires_at)
        http_request = mcp._mcp_server.request_context.request
        header = http_request.headers.get("X-Embedding-Caddy-Request-ID", "") if isinstance(http_request, Request) else ""
        base_url = f"https://{PUBLIC_HOST}" if CADDY_REQUEST_ID.fullmatch(header) else f"http://127.0.0.1:{port}"
        query = urlencode({"exp": str(expires_at), "enc": chosen, "sig": sig})
        return {
            "job_id": job_id,
            "state": status["state"],
            "done": status["done"],
            "total": status["total"],
            "encoding": chosen,
            "format": "jsonl",
            "expires_at": expires_at,
            "url": f"{base_url}/jobs/{job_id}/results.jsonl?{query}",
        }

    @mcp.tool(annotations=CANCEL)
    def cancel_embedding_job(job_id: JOB_ID) -> dict[str, Any]:
        """Cancel a job at the next item boundary and retain all completed items."""
        return call(store.cancel, job_id, scheduler.active_job)

    @mcp.tool(annotations=WRITE)
    async def register_media(mime_type: MIME_TYPES, data_base64: Annotated[str, Field(max_length=MAX_MEDIA_BASE64)]) -> dict[str, Any]:
        """Validate and register up to 4 MiB of PNG, JPEG, WAV, or MP4 data. Returns a content-addressed media ID."""
        async with media_validation:
            try:
                data = await asyncio.to_thread(validate_media, mime_type, data_base64)
            except Failure as exc:
                fail_tool(exc.info)
            return call(store.register_media, mime_type, data)

    @mcp.tool(annotations=READ)
    def list_tokenizers(family: TOKENIZER_FAMILIES | None = None,
                        algorithm: TOKENIZER_ALGORITHMS | None = None) -> dict[str, Any]:
        """List standalone offline tokenizers (OpenAI, Qwen3, DeepSeek, Llama 3, Gemma 3, Mistral, XLM-R, BERT, mT5, LLM-jp-3) without loading GGUF weights."""
        return call(tokenizer_registry.list_tokenizers, family=family, algorithm=algorithm)

    @mcp.tool(annotations=READ)
    async def tokenize(tokenizer: TOKENIZER_IDS, text: TOKENIZER_TEXT,
                       add_special_tokens: StrictBool = False,
                       allow_special_tokens_in_text: StrictBool = False,
                       include_tokens: StrictBool = True,
                       include_offsets: StrictBool = True,
                       include_bytes: StrictBool = False) -> dict[str, Any]:
        """Tokenize raw text with a standalone offline tokenizer. Returns token_ids, tokens, offsets, UTF-8 split count, compression ratios and roundtrip check."""
        def run():
            return tokenizer_registry.tokenize(
                tokenizer,
                text,
                add_special_tokens=add_special_tokens,
                allow_special_tokens_in_text=allow_special_tokens_in_text,
                include_tokens=include_tokens,
                include_offsets=include_offsets,
                include_bytes=include_bytes,
            )

        try:
            return await asyncio.to_thread(run)
        except Failure as exc:
            fail_tool(exc.info)

    @mcp.tool(annotations=READ)
    async def detokenize(tokenizer: TOKENIZER_IDS,
                         token_ids: Annotated[list[TOKEN_ID], Field(min_length=0, max_length=MAX_DETOKENIZE_IDS)],
                         skip_special_tokens: StrictBool = False,
                         include_per_token: StrictBool = False) -> dict[str, Any]:
        """Decode token IDs back into text and optionally inspect each token's bytes, UTF-8 validity and special flag."""
        def run():
            return tokenizer_registry.detokenize(
                tokenizer,
                token_ids,
                skip_special_tokens=skip_special_tokens,
                include_per_token=include_per_token,
            )

        try:
            return await asyncio.to_thread(run)
        except Failure as exc:
            fail_tool(exc.info)

    @mcp.tool(annotations=READ)
    async def compare_tokenizers(
        tokenizers: Literal["all"] | Annotated[list[TOKENIZER_IDS], Field(min_length=1, max_length=MAX_TOKENIZER_COMPARE)],
        texts: Annotated[list[TOKENIZER_TEXT], Field(min_length=1, max_length=MAX_TOKENIZER_TEXTS)],
        add_special_tokens: StrictBool = False,
        allow_special_tokens_in_text: StrictBool = False,
        include_tokens: StrictBool = False,
        include_token_ids: StrictBool = False,
        include_offsets: StrictBool = False,
        expected_tokenizer_count: Annotated[StrictInt, Field(ge=1, le=MAX_TOKENIZER_COMPARE)] | None = None,
        expected_text_count: Annotated[StrictInt, Field(ge=1, le=MAX_TOKENIZER_TEXTS)] | None = None,
    ) -> dict[str, Any]:
        """Compare multiple tokenizers across up to 32 texts in one call. Returns token counts, compression ratios, UTF-8 splits, roundtrip checks and token-count ranking."""
        del expected_tokenizer_count, expected_text_count  # Verified at MCP ingress before coercion.
        selected = list(TOKENIZER_SPECS.keys()) if tokenizers == "all" else list(tokenizers)

        def run():
            return tokenizer_registry.compare(
                selected,
                texts,
                add_special_tokens=add_special_tokens,
                allow_special_tokens_in_text=allow_special_tokens_in_text,
                include_tokens=include_tokens,
                include_token_ids=include_token_ids,
                include_offsets=include_offsets,
            )

        try:
            return await asyncio.to_thread(run)
        except Failure as exc:
            fail_tool(exc.info)

    @mcp.tool(annotations=READ)
    async def inspect_vocab(
        tokenizer: TOKENIZER_IDS,
        token_ids: Annotated[list[TOKEN_ID], Field(min_length=1, max_length=MAX_VOCAB_ITEMS)] | None = None,
        tokens: Annotated[list[Annotated[str, Field(min_length=1, max_length=256)]], Field(min_length=1, max_length=MAX_VOCAB_ITEMS)] | None = None,
        query: Annotated[str, Field(min_length=1, max_length=256)] | None = None,
        match_mode: VOCAB_MATCH_MODES = "contains",
        limit: Annotated[StrictInt, Field(ge=1, le=MAX_VOCAB_ITEMS)] = 32,
        include_special_tokens: StrictBool = True,
    ) -> dict[str, Any]:
        """Look up vocabulary entries by ID, exact token string, or substring/prefix query."""
        def run():
            return tokenizer_registry.inspect_vocab(
                tokenizer,
                token_ids=token_ids,
                tokens=tokens,
                query=query,
                match_mode=match_mode,
                limit=limit,
                include_special_tokens=include_special_tokens,
            )

        try:
            return await asyncio.to_thread(run)
        except Failure as exc:
            fail_tool(exc.info)

    for tool in mcp._tool_manager.list_tools():
        protect_schema(tool)
        if tool.name in {"inspect_input", "embed", "embed_batch", "compare_texts",
                         "embed_mask_sweep", "start_mask_sweep_job", "submit_embedding_job", "embed_set",
                         "inspect_sequence_set", "embed_sequence_set",
                         "list_tokenizers", "tokenize", "detokenize", "compare_tokenizers", "inspect_vocab"}:
            tool.fn_metadata = TextArguments(**dict(tool.fn_metadata))
            tool.parameters["additionalProperties"] = False
    log_tool_calls(mcp)
    app = mcp.streamable_http_app()
    transport_security = TransportSecurityMiddleware(security)

    async def no_standalone_stream(request):
        rejection = await transport_security.validate_request(request)
        if rejection is not None:
            return rejection
        return Response(status_code=405, headers={"Allow": "POST"})

    # All tool responses use POST. Decline optional GET streams before FastMCP opens one.
    app.router.routes.insert(0, Route(mcp.settings.streamable_http_path, no_standalone_stream, methods=["GET", "HEAD"]))

    async def public_models(_):
        models = [
            {
                "id": model["id"],
                "name": model["name"],
                "dimension": model["dimension"],
                "max_tokens": model["max_tokens"],
                "modalities": ["text"] if model["projector_present"] is False else model["modalities"],
            }
            for model in list_models()["models"]
            if model["weights_present"]
        ]
        return JSONResponse({"models": models}, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    async def health(_):
        healthy = scheduler.task is not None and not scheduler.task.done()
        return JSONResponse({"status": "ok" if healthy else "unavailable",
                             "version": version(worker.version), "engine_version": worker.version},
                            status_code=200 if healthy else 503)

    async def job_results_download(request):
        job_id = request.path_params["job_id"]
        encoding = request.query_params.get("enc", "")
        expires_raw = request.query_params.get("exp", "")
        sig = request.query_params.get("sig", "")
        if not verify_download(signing_key, job_id, encoding, expires_raw, sig):
            return JSONResponse({"error": "Invalid or expired download link"}, status_code=403,
                                headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
        try:
            status = store.status(job_id)
        except Failure:
            return JSONResponse({"error": "Job not found"}, status_code=404,
                                headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
        headers = {
            "Cache-Control": "no-store",
            "Content-Disposition": f'attachment; filename="{job_id}.jsonl"',
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "X-Embedding-Job-Done": str(status["done"]),
            "X-Embedding-Job-Total": str(status["total"]),
            "X-Embedding-Job-State": status["state"],
        }
        if request.method == "HEAD":
            return Response(status_code=200, headers=headers, media_type="application/x-ndjson")

        async def stream():
            count = 0
            for item in store.iter_results(job_id, encoding):
                count += 1
                yield (canonical(item) + "\n").encode("utf-8")
            logger.info("job_download %s", canonical({
                "job_id": job_id, "encoding": encoding, "items": count, "state": status["state"],
            }))

        return StreamingResponse(stream(), media_type="application/x-ndjson", headers=headers)

    async def public_tokenizers(_):
        items = [
            {
                "id": item["id"],
                "name": item["name"],
                "family": item["family"],
                "algorithm": item["algorithm"],
                "vocab_size": item["vocab_size"],
                "representative_models": item["representative_models"],
                "embedding_model_ids": item["embedding_model_ids"],
            }
            for item in tokenizer_registry.list_tokenizers()["tokenizers"]
            if item["assets_present"]
        ]
        return JSONResponse({"tokenizers": items}, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    app.add_route("/jobs/{job_id}/results.jsonl", job_results_download, methods=["GET", "HEAD"])
    app.add_route("/models.json", public_models, methods=["GET"])
    app.add_route("/tokenizers.json", public_tokenizers, methods=["GET"])
    app.add_route("/healthz", health, methods=["GET"])
    return StaticBearer(app, token) if token is not None else app


@contextmanager
def lock_state(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if directory.stat().st_mode & 0o077:
        raise ValueError("The state directory must be private to the service user")
    with (directory / "server.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another MCP server owns this state directory") from exc
        yield


async def serve(args):
    token = token_from_file(args.bearer_token_file)
    args.runtime_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.runtime_dir.stat().st_mode & 0o077:
        raise ValueError("The worker socket directory must be private to the service user")
    with lock_state(args.state_dir):
        worker = Worker(args.worker, args.assets, args.runtime_dir, args.threads, args.idle_seconds, args.min_available_mib)
        tokenizer_registry = TokenizerRegistry(args.assets)
        openai_cache = OpenAIEmbeddingCache(
            args.state_dir / "openai_cache.sqlite3",
            max_entries=args.openai_cache_max_entries,
            max_bytes=args.openai_cache_max_bytes,
            ttl_seconds=args.openai_cache_ttl_seconds,
        )
        openai_client = OpenAIEmbeddingClient(
            tokenizer_registry,
            env_file=args.openai_env_file,
            base_url=args.openai_base_url,
            cache=openai_cache,
        )
        storage = Storage(args.state_dir / "embeddings.sqlite3", args.job_ttl_seconds)
        try:
            async with Scheduler(worker, storage, args.sync_timeout_sec, args.sweep_ttl_sec,
                                 openai_client=openai_client) as scheduler:
                app = create_app(scheduler, args.port, token)
                server = uvicorn.Server(uvicorn.Config(
                    app, host="127.0.0.1", port=args.port, access_log=False, proxy_headers=False,
                    limit_concurrency=64, timeout_graceful_shutdown=8,
                ))

                def scheduler_finished(task):
                    if not task.cancelled() and task.exception():
                        logger.error("Embedding scheduler exited", exc_info=task.exception())
                        server.should_exit = True

                scheduler.task.add_done_callback(scheduler_finished)
                logger.info("CPU Embedding MCP %s, engine %s", version(worker.version), worker.version)
                # Uvicorn re-raises SIGTERM after its HTTP shutdown. Let the
                # scheduler's async context reap its separate worker process group.
                def shutdown(*_):
                    server.should_exit = True

                previous = signal.signal(signal.SIGTERM, shutdown)
                try:
                    await server.serve()
                finally:
                    signal.signal(signal.SIGTERM, previous)
        finally:
            storage.close()
            openai_cache.close()


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description="Run the local CPU embedding MCP server")
    cache = Path(os.environ.get("EMBED_ASSET_CACHE", ROOT / ".assets"))
    runtime_dir = Path(os.environ.get("XDG_RUNTIME_DIR", ROOT / ".assets"))
    parser.add_argument("--worker", type=Path, default=ROOT / ".assets/embedding-worker/current")
    parser.add_argument("--assets", type=Path, default=cache)
    parser.add_argument("--state-dir", type=Path, default=Path.home() / ".local/state/embedding-mcp")
    parser.add_argument("--runtime-dir", type=Path, default=runtime_dir / "embedding-mcp")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--threads", type=int, default=os.environ.get("EMBEDDING_THREADS", "4"),
                        help="CPU inference threads for both single and batched execution (1–4, default 4)")
    parser.add_argument("--idle-seconds", type=float, default=os.environ.get("EMBED_MCP_IDLE_SECONDS", "300"),
                        help="Idle unload timeout in seconds (1–86400; default EMBED_MCP_IDLE_SECONDS or 300)")
    parser.add_argument("--min-available-mib", type=int, default=3072)
    parser.add_argument("--job-ttl-seconds", type=int, default=86400)
    parser.add_argument("--sync-timeout-sec", type=float,
                        default=os.environ.get("EMBEDDING_SYNC_TIMEOUT_SEC", str(DEFAULT_SYNC_TIMEOUT)),
                        help="Synchronous queue and CPU deadline in seconds (1–3600, default 240)")
    parser.add_argument("--sweep-ttl-sec", type=int,
                        default=os.environ.get("EMBEDDING_SWEEP_JOB_TTL_SEC", str(DEFAULT_SWEEP_TTL)),
                        help="In-memory mask sweep retention after completion (1–86400 seconds, default 900)")
    parser.add_argument("--bearer-token-file", type=Path, default=os.environ.get("EMBED_MCP_BEARER_FILE"))
    parser.add_argument("--openai-env-file", type=Path, default=os.environ.get("EMBED_MCP_OPENAI_ENV_FILE"),
                        help="Private env file (mode 0600) from which only OPENAI_API_KEY is read")
    parser.add_argument("--openai-base-url", type=str, default=os.environ.get("EMBED_MCP_OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL),
                        help="OpenAI Embeddings API base URL (default https://api.openai.com/v1)")
    parser.add_argument("--openai-cache-max-entries", type=int,
                        default=os.environ.get("EMBED_MCP_OPENAI_CACHE_MAX_ENTRIES", str(DEFAULT_OPENAI_CACHE_MAX_ENTRIES)),
                        help="Maximum cached OpenAI embeddings (0 disables cache, default 32768)")
    parser.add_argument("--openai-cache-max-bytes", type=int,
                        default=os.environ.get("EMBED_MCP_OPENAI_CACHE_MAX_BYTES", str(DEFAULT_OPENAI_CACHE_MAX_BYTES)),
                        help="Maximum total vector bytes in the OpenAI embedding cache (0 disables cache, default 256 MiB)")
    parser.add_argument("--openai-cache-ttl-seconds", type=float,
                        default=os.environ.get("EMBED_MCP_OPENAI_CACHE_TTL_SECONDS", "0"),
                        help="Optional TTL in seconds for cached OpenAI embeddings (0 disables time expiry)")
    parser.add_argument("--version", action="store_true")
    args = parser.parse_args()
    if args.version:
        engine = json.loads((args.worker / "manifest.json").read_text())["version"]
        print(f"{version(engine)} (llama.cpp {engine})")
        return
    if (not 1 <= args.port <= 65535 or not 1 <= args.threads <= 4 or not 1 <= args.idle_seconds <= 86400
            or not 1 <= args.sync_timeout_sec <= 3600 or not 1 <= args.sweep_ttl_sec <= 86400
            or args.min_available_mib < 0 or args.job_ttl_seconds < 1
            or args.openai_cache_max_entries < 0 or args.openai_cache_max_bytes < 0
            or not math.isfinite(args.openai_cache_ttl_seconds) or args.openai_cache_ttl_seconds < 0):
        parser.error("Invalid port, thread count, timeout, idle duration, memory threshold, job retention, or cache settings")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # Each stateless request ends a transient transport and logs "Terminating session: None".
    logging.getLogger("mcp.server.streamable_http").setLevel(logging.WARNING)
    # The completion event replaces generic dispatch messages and logs only known tool names.
    logging.getLogger("mcp.server.lowlevel.server").addFilter(
        lambda record: record.msg != "Tool '%s' not listed, no validation will be performed"
        and (record.msg, record.args) != ("Processing request of type %s", ("CallToolRequest",))
    )
    asyncio.run(serve(args))


if __name__ == "__main__":
    main()
