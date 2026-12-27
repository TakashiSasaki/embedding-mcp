import asyncio
import base64
from collections import deque
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import file_digest
import json
import logging
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import time

import httpx

from contracts import (
    ASSET_LOCK, FULL_ATTENTION_LAYERS, MEDIA_KINDS, MODELS, Failure, MAX_INPUT_MEDIA_BYTES, MAX_TEXT_BYTES,
    digest, encode_f32, is_openai_model, mask_id, mask_scopes,
)
from similarity import truncate
from sequence_sets import evaluate_sequence_set
from spans import RequestSpans, needs_selector_layout
from sweeps import DEFAULT_SWEEP_TTL, SweepJobs

DEFAULT_SYNC_TIMEOUT = 240
JOB_ITEM_DEADLINE = 180
MAX_INTERACTIVE_QUEUE = 32
logger = logging.getLogger(__name__)


def layout_namespace(identity):
    """Layout depends on the tokenizer and its artifacts, independent of a service build."""
    return digest({k: identity[k] for k in ("model", "model_sha256", "upstream_commit", "projector_sha256", "media_tools")})


def aggregate_masses(model, stats, granularity):
    """Reduce validated layer-major rows. All heads receive equal weight."""
    if granularity == "head":
        return stats

    def means(rows):
        return {name: math.fsum(r["span_mass"][name] for r in rows) / len(rows)
                for name in rows[0]["span_mass"]}

    if granularity == "layer":
        heads = MODELS[model]["heads"]
        return [{"layer": i // heads, "span_mass": means(stats[i:i + heads])}
                for i in range(0, len(stats), heads)]
    result = {"mean_all": means(stats)}
    if full := FULL_ATTENTION_LAYERS.get(model):
        result["mean_full"] = means([r for r in stats if r["layer"] in full])
        result["mean_sliding"] = means([r for r in stats if r["layer"] not in full])
    return result


def text_observations(model, body, value):
    norm = value["raw_norm"]
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("Invalid pre-normalization norm")
    result = {"raw_norm": norm}
    spec = MODELS[model]
    if "pool_span" in body:
        result["pool_span"] = [body["pool_span"]["start"], body["pool_span"]["end"]]
    if "pool_span" in body or "pooling_override" in body or "layer_probe_layers" in body:
        result["pooling"] = body.get("pooling_override", "mean" if "pool_span" in body else spec["pooling"])
    if "position_ids" in body:
        result["position_ids"] = body["position_ids"]
    if body.get("pad_gemm_rows"):
        result["pad_gemm_rows"] = True
    if span := body.get("return_token_states_span"):
        states = value["token_states"]
        width = states["dimension"]
        if (states["encoding"] != "f32_base64" or type(width) is not int or width != MODELS[model]["state_dimension"]
                or states["start"] != span["start"] or states["end"] != span["end"]
                or len(base64.b64decode(states["data"], validate=True)) != 4 * width * (span["end"] - span["start"])):
            raise ValueError("Invalid final state tensor")
        result["token_states"] = states
    if layers := body.get("layer_probe_layers"):
        probes = value["layer_probes"]
        if [p["layer"] for p in probes] != layers:
            raise ValueError("Missing layer probes")
        for p in probes:
            if p["dimension"] != spec["state_dimension"] or not math.isfinite(p["raw_norm"]) or p["raw_norm"] < 0:
                raise ValueError("Invalid layer probe")
            if body.get("return_layer_vectors") and (
                    p["encoding"] != "f32_base64" or len(base64.b64decode(p["vector"], validate=True)) != 4 * p["dimension"]):
                raise ValueError("Invalid layer probe vector")
        result["layer_probes"] = probes
    pairs = body.get("span_pairs")
    if body.get("attention_stats") or pairs:
        stats = value["attention_stats"]
        if len(stats) != spec["layers"] * spec["heads"]:
            raise ValueError("Missing attention summaries")
        for i, row in enumerate(stats):
            if (row["layer"], row["head"]) != divmod(i, spec["heads"]):
                raise ValueError("Unexpected attention summary order")
            if pairs:
                masses = row["span_mass"]
                if len(masses) != len(pairs) or not all(0 <= x <= 1 for x in masses):
                    raise ValueError("Invalid span attention mass")
                row["span_mass"] = {p["name"]: x for p, x in zip(pairs, masses, strict=True)}
            if not body.get("attention_stats"):
                continue
            if not -1e-5 <= row["mean_entropy"] <= math.log(value["token_count"]) + 1e-4:
                raise ValueError("Invalid attention entropy")
            for metric in ("mean_first", "mean_last", "mean_self", "mean_bos", "mean_eos"):
                if metric in ("mean_bos", "mean_eos") and row[metric] is None:
                    continue
                if not 0 <= row[metric] <= 1.00001:
                    raise ValueError("Invalid attention weight")
        result["attention_stats"] = aggregate_masses(model, stats, body.get("span_pairs_granularity", "head"))
    return result


@dataclass
class CallTimings:
    queued_at: float | None = None
    first_started_at: float | None = None
    phase_seconds: dict[str, float] = field(default_factory=dict)
    inference_count: int = 0
    openai_cache_hits: int = 0
    openai_cache_misses: int = 0
    active_phase: tuple[str, float] | None = None

    @contextmanager
    def measure(self, phase):
        start = time.monotonic()
        self.active_phase = (phase, start)
        try:
            yield
        finally:
            self.phase_seconds[phase] = self.phase_seconds.get(phase, 0.0) + (time.monotonic() - start)
            self.active_phase = None

    def log_fields(self, now):
        seconds = self.phase_seconds.copy()
        # A deadline can finish the tool call while its worker phase is still running.
        if self.active_phase is not None:
            phase, start = self.active_phase
            seconds[phase] = seconds.get(phase, 0.0) + (now - start)
        if self.queued_at is not None:
            start = self.first_started_at if self.first_started_at is not None else now
            seconds["queue_wait"] = start - self.queued_at
        fields = {"inference_count": self.inference_count,
                  **{f"{phase}_ms": round(duration * 1000, 3) for phase, duration in seconds.items()}}
        if self.openai_cache_hits or self.openai_cache_misses:
            fields["openai_cache_hits"] = self.openai_cache_hits
            fields["openai_cache_misses"] = self.openai_cache_misses
        return fields


current_call_timings: ContextVar[CallTimings | None] = ContextVar("current_call_timings", default=None)


def available_mib():
    with open("/proc/meminfo") as meminfo:
        for line in meminfo:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    raise RuntimeError("Linux MemAvailable is unavailable")


def sha_file(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def asset_entry(model):
    return ASSET_LOCK["groups"][model][0]


def tool_version(program):
    output = subprocess.check_output([program, "-version"], text=True, timeout=5, env=clean_worker_env())
    return output.splitlines()[0]


def clean_worker_env():
    return {
        "PATH": os.defpath,
        "LANG": "C.UTF-8",
        "TZ": "UTC",
        "OMP_DYNAMIC": "FALSE",
    }


def rss_mib(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    except FileNotFoundError:
        pass
    return None


class Worker:
    def __init__(self, release, assets, socket_root, threads, idle_seconds, min_available_mib):
        self.release = release.resolve()
        self.assets = assets.resolve()
        self.socket_root = socket_root.resolve()
        self.threads = threads
        self.idle_seconds = idle_seconds
        self.min_available_mib = min_available_mib
        self.env = clean_worker_env()
        self.manifest = json.loads((self.release / "manifest.json").read_text())
        self.version = self.manifest["version"]
        if (self.manifest["upstream_commit"] != ASSET_LOCK["runtime"]["commit"] or
                not re.fullmatch(r"0\.9\.0-dev\+local\.[0-9a-f]{12}(?:\.dirty)?", self.version) or
                digest(self.manifest["files"]) != self.manifest["artifact_id"]):
            raise RuntimeError("Unexpected llama.cpp worker manifest")
        self.engine_id = self.manifest["artifact_id"]
        self.media_tools = {tool: tool_version(tool) for tool in ("ffmpeg", "ffprobe")}
        self.verified = {}
        self.process = None
        self.directory = None
        self.client = None
        self.profile = None
        self.started_at = None
        self.last_used = None
        self.load_seconds = None
        self.last_unload = None
        self.phase = "unloaded"

    def identity(self, model, media):
        return {
            "engine_version": self.version,
            "engine_id": self.engine_id,
            "upstream_commit": self.manifest["upstream_commit"],
            "model": model,
            "model_sha256": asset_entry(model)["sha256"],
            "projector_sha256": asset_entry("embeddinggemma2-media")["sha256"] if media else None,
            "media_tools": self.media_tools if media else None,
            "threads": self.threads,
        }

    def _verify(self, path, sha, size=None):
        before = path.stat()
        signature = (before.st_dev, before.st_ino, before.st_size, before.st_ctime_ns, before.st_mtime_ns, sha)
        if self.verified.get(path) == signature:
            return
        if (size is not None and before.st_size != size) or sha_file(path) != sha:
            raise ValueError(f"SHA-256 mismatch for {path.name}")
        after = path.stat()
        if (after.st_dev, after.st_ino, after.st_size, after.st_ctime_ns, after.st_mtime_ns) != signature[:-1]:
            raise ValueError(f"Asset changed during verification: {path.name}")
        self.verified[path] = signature

    def _verify_profile(self, model, media):
        try:
            for name, sha in self.manifest["files"].items():
                self._verify(self.release / name, sha)
        except (ValueError, OSError) as exc:
            logger.error("Invalid worker release: %s", exc)
            raise Failure("worker_unavailable", "The configured llama.cpp build failed verification") from exc
        paths = []
        try:
            for item in ([model, "embeddinggemma2-media"] if media else [model]):
                entry = asset_entry(item)
                path = self.assets / entry["path"]
                self._verify(path, entry["sha256"], entry["bytes"])
                paths.append(str(path))
        except (ValueError, OSError) as exc:
            logger.error("Invalid model asset: %s", exc)
            raise Failure("model_unavailable", f"Verified weights for {model} are unavailable") from exc
        return paths

    async def ensure(self, model, media):
        if self.process and self.process.returncode is None and self.profile[0] == model and (self.profile[1] or not media):
            return
        if self.process:
            await self.stop("profile_change" if self.process.returncode is None else "worker_exit")

        self.phase = "loading"
        self.profile = (model, media)
        start = time.monotonic()
        paths = await asyncio.to_thread(self._verify_profile, model, media)
        self.directory = tempfile.TemporaryDirectory(prefix="worker-", dir=self.socket_root)
        socket = Path(self.directory.name) / "llama.sock"
        if len(os.fsencode(socket)) > 107:
            raise Failure("worker_unavailable", "Worker socket path is too long")
        spec = MODELS[model]
        tokens = str(spec["max_tokens"])
        command = [
            str(self.release / "llama-server"), "--host", str(socket), "-m", paths[0],
            "--embedding", "--embd-normalize", "2", "--pooling", spec["pooling"], "-ngl", "0",
            "-np", "1", "-fa", "off", "-t", str(self.threads), "-tb", str(self.threads),
            "-c", tokens, "-b", tokens, "-ub", tokens,
            "--no-cache-prompt", "--no-context-shift", "--no-webui", "--offline", "--log-verbosity", "2",
        ]
        if media:
            command += ["--mmproj", paths[1], "--no-mmproj-offload", "--video-fps", "2"]
        else:
            command += ["--no-mmproj"]
        env = {**self.env, "TMPDIR": self.directory.name}
        try:
            self.process = await asyncio.create_subprocess_exec(*command, cwd=self.directory.name, env=env,
                                                                 start_new_session=True)
        except OSError as exc:
            raise Failure("worker_unavailable", "Unable to start the configured llama.cpp worker", retryable=True) from exc
        self.client = httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(uds=str(socket)), base_url="http://localhost",
                                        timeout=None, trust_env=False)
        async with asyncio.timeout(60):
            while self.process.returncode is None:
                try:
                    ready = await self.client.get("/health", timeout=1)
                    if ready.is_success:
                        self.load_seconds = round(time.monotonic() - start, 3)
                        self.started_at = time.time()
                        self.phase = "ready"
                        logger.info("Loaded worker %s for %s%s in %.3f seconds", self.version, model,
                                    " with media" if media else "", self.load_seconds)
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.1)
        raise Failure("worker_unavailable", f"llama.cpp exited while loading {model}", retryable=True)

    async def stop(self, reason):
        if self.phase == "unloaded":
            return
        self.phase = "unloading"
        if self.process:
            pgid = self.process.pid
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(self.process.wait(), timeout=2)
            except TimeoutError:
                pass
            finally:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                await self.process.wait()
        if self.client:
            await self.client.aclose()
        if self.directory:
            self.directory.cleanup()
        self.process = self.client = self.directory = self.profile = self.started_at = self.last_used = None
        self.last_unload = {"reason": reason, "at": time.time()}
        self.phase = "unloaded"
        logger.info("Released worker memory (%s)", reason)

    async def maintain(self, memory):
        if self.process and self.process.returncode is not None:
            await self.stop("worker_exit")
        elif self.process and memory < self.min_available_mib:
            await self.stop("memory_pressure")
        elif self.last_used is not None and time.monotonic() - self.last_used >= self.idle_seconds:
            await self.stop("idle")

    async def request(self, model, media, body, inspect, deadline, timings=None, cancelled=None):
        try:
            async with asyncio.timeout_at(deadline):
                with timings.measure("worker_prepare") if timings is not None else nullcontext():
                    await self.ensure(model, media)
                if cancelled is not None and cancelled():
                    # A soft sweep budget can expire during a cold load or the
                    # layout preflight. Leave the warm worker available, but do
                    # not dispatch a long inference for an abandoned item.
                    self.last_used = time.monotonic()
                    raise Failure("deadline_exceeded", "The caller stopped waiting for this item", retryable=True)
                with timings.measure("worker_request") if timings is not None else nullcontext():
                    if not inspect and timings is not None:
                        timings.inference_count += 1
                    response = await self.client.post("/local/layout" if inspect else "/local/embedding", json=body)
                self.last_used = time.monotonic()
            value = response.json()
        except TimeoutError as exc:
            await self.stop("deadline")
            raise Failure("deadline_exceeded", "The request exceeded its CPU deadline", retryable=True) from exc
        except (httpx.HTTPError, ValueError) as exc:
            await self.stop("worker_error")
            raise Failure("worker_unavailable", "The llama.cpp worker disconnected or returned invalid JSON",
                          retryable=True) from exc
        except Failure as exc:
            if exc.info["code"] != "deadline_exceeded":
                await self.stop("load_error")
            raise
        if response.status_code == 400:
            error = value.get("error", value)
            raise Failure("invalid_input", error.get("message", "The model rejected the input or its mask"))
        if not response.is_success:
            raise Failure("compute_error", "The llama.cpp worker could not complete the embedding", retryable=True)
        return value

    def status(self):
        process = self.process
        return {
            "phase": self.phase,
            "model": self.profile[0] if self.profile else None,
            "media_profile": self.profile[1] if self.profile else False,
            "pid": process.pid if process and process.returncode is None else None,
            "rss_mib": rss_mib(process.pid) if process and process.returncode is None else None,
            "loaded_at": self.started_at,
            "load_seconds": self.load_seconds,
            "idle_seconds": None if self.last_used is None else round(time.monotonic() - self.last_used, 2),
            "idle_limit_seconds": self.idle_seconds,
            "min_available_mib": self.min_available_mib,
            "threads": self.threads,
            "last_unload": self.last_unload,
            "engine_version": self.version,
            "engine_id": self.engine_id,
        }


@dataclass
class Interactive:
    model: str
    item: dict
    inspect: bool
    deadline: float
    future: asyncio.Future
    timings: CallTimings | None
    spans: RequestSpans


class Scheduler:
    def __init__(self, worker, storage, sync_timeout=DEFAULT_SYNC_TIMEOUT, sweep_ttl=DEFAULT_SWEEP_TTL,
                 openai_client=None):
        self.worker = worker
        self.storage = storage
        self.openai_client = openai_client
        self.queue = deque()
        self.background = deque()
        self.sync_timeout = sync_timeout
        self.sweeps = SweepJobs(sweep_ttl)
        self.sweep_slots = 0
        self.wake = asyncio.Event()
        self.active_job = None
        self.active_request = None
        self.task = None

    async def __aenter__(self):
        self.task = asyncio.create_task(self.run())
        return self

    async def __aexit__(self, *_):
        await self.sweeps.close()
        self.task.cancel()
        try:
            await self.task
        except asyncio.CancelledError:
            pass
        finally:
            await self.worker.stop("shutdown")

    async def interactive(self, model, items, *, inspect=False, deadline=None, spans=None, background=False):
        loop = asyncio.get_running_loop()
        if deadline is None:
            deadline = loop.time() + (JOB_ITEM_DEADLINE if background else self.sync_timeout)
        if is_openai_model(model):
            if self.openai_client is None:
                err = {"error": Failure("model_unavailable", f"OpenAI backend is not configured for {model}").info}
                return [err for _ in items]
            timings = current_call_timings.get()
            if inspect:
                results = [await self.openai_client.inspect_item(model, item) for item in items]
            else:
                phase = timings.measure("openai_request") if timings is not None else nullcontext()
                with phase:
                    if hasattr(self.openai_client, "embed_items_with_stats"):
                        results, stats = await self.openai_client.embed_items_with_stats(model, items, deadline)
                    else:
                        results = await self.openai_client.embed_items(model, items, deadline)
                        hits = sum(1 for r in results if r.get("cached") is True)
                        ok = sum(1 for r in results if "error" not in r)
                        stats = {"api_inputs": ok - hits, "cache_hits": hits, "cache_misses": ok - hits}
                if timings is not None:
                    timings.inference_count += stats["api_inputs"]
                    timings.openai_cache_hits += stats["cache_hits"]
                    timings.openai_cache_misses += stats["cache_misses"]
            return results
        if background:
            queue = self.background = deque(e for e in self.background if not e.future.done())
        else:
            queue = self.queue = deque(e for e in self.queue if not e.future.done())
        if len(queue) + len(items) > MAX_INTERACTIVE_QUEUE:
            raise Failure("queue_full", "The interactive queue is full", retryable=True)
        spans = spans or RequestSpans()
        timings = current_call_timings.get()
        if timings is not None and timings.queued_at is None:
            timings.queued_at = time.monotonic()
        futures = []
        for item in items:
            future = loop.create_future()
            futures.append(future)
            queue.append(Interactive(model, item, inspect, deadline, future, timings, spans))
        self.wake.set()
        try:
            await asyncio.wait(futures, timeout=max(0, deadline - loop.time()))
            missing = {"error": Failure("deadline_exceeded", "The request exceeded its CPU deadline", retryable=True).info}
            return [future.result() if future.done() else missing for future in futures]
        finally:
            for future in futures:
                if not future.done():
                    future.cancel()

    def prepare(self, model, item, *, inspect=False):
        text_bytes = 0
        media_bytes = 0
        media_parts = 0
        parts = []
        for part in item["parts"]:
            if part["type"] == "text":
                text_bytes += len(part["text"].encode())
                parts.append(part)
                continue
            if model != "embeddinggemma2":
                raise Failure("unsupported_modality", f"{model} only accepts text input")
            media_parts += 1
            if media_parts > 4:
                raise Failure("invalid_input", "An item accepts up to four media parts")
            media = self.storage.get_media(part["media_id"], data=True)
            if MEDIA_KINDS[media["mime"]] != part["type"]:
                raise Failure("invalid_input", "The part type does not match the registered MIME type")
            media_bytes += media["size"]
            if media_bytes > MAX_INPUT_MEDIA_BYTES:
                raise Failure("invalid_input", "Total media per item must fit within 8 MiB")
            parts.append({**part, "data": base64.b64encode(media["data"]).decode("ascii")})

        if text_bytes > MAX_TEXT_BYTES or not (text_bytes or media_bytes):
            raise Failure("invalid_input", "Provide nonempty input with at most 32 KiB of UTF-8 text")
        spec = MODELS[model]
        identity = self.worker.identity(model, bool(media_bytes))
        body = {"parts": parts, "max_tokens": spec["max_tokens"],
                "layout_namespace": layout_namespace(identity)}
        options = ("include_tokens", "pool_span", "return_token_states_span", "attention_stats", "span_pairs",
                   "span_pairs_granularity", "pad_gemm_rows",
                   "position_ids", "reset_span_positions", "pooling_override", "layer_probe_layers", "return_layer_vectors")
        mask = item["mask"] or {}
        if media_parts and ("output_dim" in item or any(key in item for key in options) or mask.get("preset") or mask.get("head_scales")
                            or mask.get("allow_empty_row") or any(
                                "bias" in r or r.get("diagonal") or needs_selector_layout(r["query"])
                                or needs_selector_layout(r["key"]) for r in mask.get("rules", []))):
            raise Failure("unsupported_modality", "Token observations and experimental mask options require text only")
        if item.get("pad_gemm_rows") and model != "embeddinggemma2":
            raise Failure("invalid_input", "pad_gemm_rows requires embeddinggemma2")
        if ("position_ids" in item or "reset_span_positions" in item) and model not in ("qwen3", "embeddinggemma2"):
            raise Failure("invalid_input", f"position_ids requires RoPE. {model} uses absolute position embeddings")
        if layers := item.get("layer_probe_layers"):
            if len(set(layers)) != len(layers) or max(layers) >= spec["layers"]:
                raise Failure("invalid_input", f"Specify distinct layer_probe_layers in range for {model}")
            body["probe_pooling"] = "mean" if "pool_span" in item else spec["pooling"]
        for key in options:
            if key in item:
                body[key] = item[key]
        if item["mask"] and not inspect:
            mask = item["mask"]
            if mask["layout_id"] is not None:
                body["layout_id"] = mask["layout_id"]
            body.update({k: v for k, v in mask.items() if k not in ("layout_id", "rules")})
            for rule in mask["rules"]:
                if mask["layout_id"] is None and any(rule[axis].get("kind") == "range" for axis in ("query", "key")):
                    raise Failure("invalid_input", "Inspect this input and include its layout_id to use raw ranges")
            for rule in mask_scopes(mask):
                for axis in ("layers", "heads"):
                    if rule[axis] != "all" and rule[axis][-1] >= spec[axis]:
                        raise Failure("invalid_input", f"Attention {axis} index is out of range for {model}")
            body["rules"] = mask["rules"]
        return body, identity

    async def evaluate(self, model, item, inspect, deadline, timings=None, spans=None, cancelled=None):
        try:
            if "sequence_set" in item:
                identity = self.worker.identity(model, False)

                async def request(body, layout):
                    return await self.worker.request(model, False, body, layout, deadline, timings, cancelled)

                return await evaluate_sequence_set(item["sequence_set"], identity, layout_namespace(identity),
                                                   request, inspect)
            body, identity = self.prepare(model, item, inspect=inspect)
            spans = spans or RequestSpans()

            async def get_layout(fragment=None):
                query = {key: body[key] for key in ("parts", "max_tokens", "layout_namespace")}
                if fragment is not None:
                    query["parts"] = [{"type": "text", "text": fragment}]
                query["include_piece_bytes"] = True
                return await self.worker.request(model, False, query, True, deadline, timings, cancelled)

            sections = item.get("sections")
            resolved = await spans.resolve(body, get_layout, sections)
            # If there is no selector to resolve before inference, reuse the
            # embedding route's layout. Raw text needs no piece bytes at all.
            if sections and "body" not in resolved:
                body["include_piece_bytes"] = True
            value = await self.worker.request(model, identity["projector_sha256"] is not None, body, inspect, deadline,
                                              timings, cancelled)
            result = {**identity, "layout_id": value["layout_id"], "token_count": value["token_count"]}
            if identity["projector_sha256"] is None:
                if "body" not in resolved:
                    resolved.update(await spans.named(value, sections, body["parts"], get_layout))
                result.update(formatted_text="".join(part["text"] for part in body["parts"]), resolved_spans=resolved)
            if inspect:
                if body.get("include_tokens"):
                    if (len(value["tokens"]) != value["token_count"] or len(value["token_ids"]) != value["token_count"]
                            or not all(isinstance(t, str) for t in value["tokens"])
                            or not all(type(t) is int and t >= 0 for t in value["token_ids"])):
                        raise ValueError("Invalid token alignment")
                    result.update(tokens=value["tokens"], token_ids=value["token_ids"])
                return {**result, "spans": value["spans"], "layers": MODELS[model]["layers"], "heads": MODELS[model]["heads"]}
            vector = value["embedding"]
            dimension = MODELS[model]["dimension"]
            if (value["engine_version"] != self.worker.version or len(vector) != dimension or
                    not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vector) or
                    not math.isclose(sum(v * v for v in vector), 1, abs_tol=0.001)):
                raise Failure("compute_error", "The worker returned an incompatible or invalid embedding")
            if identity["projector_sha256"] is None:
                result.update(text_observations(model, body, value))
                spans.record(body)
            mask = {**item["mask"], "rules": body["rules"]} if "rules" in body else None
            if mask is not None:
                result["rule_count"] = len(mask["rules"])
            result.update(dimension=dimension, encoding="f32_base64", embedding=encode_f32(vector),
                          mask_id=mask_id(result["layout_id"], mask))
            return truncate(result, item["output_dim"]) if "output_dim" in item else result
        except Failure as exc:
            return {"error": exc.info}
        except (KeyError, TypeError, ValueError, OSError):
            logger.exception("Invalid worker result")
            await self.worker.stop("worker_error")
            return {"error": Failure("compute_error", "Unable to validate the worker result", retryable=True).info}

    async def run_job_item(self, row):
        model, job_id, index = row["model"], row["id"], row["idx"]
        self.active_job = job_id
        try:
            identity = json.loads(row["identity"])
            if is_openai_model(model):
                if self.openai_client is None or identity != self.openai_client.identity(model):
                    self.storage.finish_job(job_id, "failed", Failure(
                        "identity_changed", "The saved OpenAI model identity differs from this deployment").info)
                    return
                item = json.loads(row["payload"])
                deadline = asyncio.get_running_loop().time() + JOB_ITEM_DEADLINE
                result = (await self.openai_client.embed_items(model, [item], deadline))[0]
                error = result.get("error")
                if error and error["code"] in ("model_unavailable", "upstream_auth_error"):
                    state = "canceled" if self.storage.status(job_id)["state"] == "canceling" else "failed"
                    self.storage.finish_job(job_id, state, error if state == "failed" else None)
                else:
                    self.storage.finish_item(job_id, index, result)
                return
            if model not in MODELS or identity != self.worker.identity(model, identity["projector_sha256"] is not None):
                self.storage.finish_job(job_id, "failed", Failure(
                    "identity_changed", "The saved engine or model identity differs from this deployment").info)
                return
            item = json.loads(row["payload"])
            result = await self.evaluate(model, item, False, asyncio.get_running_loop().time() + JOB_ITEM_DEADLINE)
            error = result.get("error")
            if error and error["code"] in ("model_unavailable", "worker_unavailable"):
                state = "canceled" if self.storage.status(job_id)["state"] == "canceling" else "failed"
                self.storage.finish_job(job_id, state, error if state == "failed" else None)
            else:
                self.storage.finish_item(job_id, index, result)
        finally:
            self.active_job = None

    async def run(self):
        next_prune = 0.0
        while True:
            now = time.monotonic()
            if now >= next_prune:
                self.storage.prune()
                next_prune = now + 30
            self.wake.clear()
            memory = available_mib()
            await self.worker.maintain(memory)
            if self.queue or (self.background and memory >= self.worker.min_available_mib):
                entry = (self.queue or self.background).popleft()
                if entry.future.done():
                    continue
                if entry.timings is not None and entry.timings.first_started_at is None:
                    entry.timings.first_started_at = time.monotonic()
                self.active_request = entry.model
                try:
                    if entry.deadline <= asyncio.get_running_loop().time():
                        result = {"error": Failure("deadline_exceeded", "The request expired in the queue", retryable=True).info}
                    elif available_mib() < self.worker.min_available_mib:
                        result = {"error": Failure("memory_pressure", "Host memory is below the worker admission limit",
                                                   retryable=True).info}
                    else:
                        result = await self.evaluate(entry.model, entry.item, entry.inspect, entry.deadline, entry.timings,
                                                     entry.spans, entry.future.cancelled)
                    if not entry.future.done():
                        entry.future.set_result(result)
                finally:
                    self.active_request = None
                continue
            if memory >= self.worker.min_available_mib:
                row = self.storage.pick()
                if row is not None:
                    await self.run_job_item(row)
                    continue
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=1)
            except TimeoutError:
                pass

    def status(self):
        memory = available_mib()
        result = {**self.worker.status(), "mem_available_mib": memory, "memory_pressure": memory < self.worker.min_available_mib,
                  "sync_timeout_sec": self.sync_timeout, "sweep_jobs": self.sweeps.status(),
                  "interactive_queued": sum(not entry.future.done() for entry in self.queue),
                  "active_request_model": self.active_request, "active_job": self.active_job,
                  "job_counts": self.storage.counts(), "scheduler_healthy": self.task is not None and not self.task.done()}
        if self.openai_client is not None and hasattr(self.openai_client, "cache_stats"):
            result["openai_cache"] = self.openai_client.cache_stats()
        return result
