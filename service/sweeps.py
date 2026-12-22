"""One-at-a-time mask sweeps on the shared CPU scheduler."""
import asyncio
from contextvars import Context
from dataclasses import dataclass, field
import json
import logging
import math
import time
from uuid import uuid4

from contracts import (Failure, MAX_ASYNC_SWEEP, MAX_PAGE, MAX_SWEEP, MODELS, TextInput, canonical,
                       normalized_item, render_embedding)
from text_tasks import NAMES
from spans import RequestSpans

logger = logging.getLogger(__name__)
MAX_RETAINED_SWEEPS = 8
MAX_SWEEP_BYTES = 24 * 1024 * 1024
MAX_PAGE_BYTES = 4 * 1024 * 1024
DEFAULT_SWEEP_TTL = 900
NORM_FIELDS = ("raw_norm", "full_dimension", "truncated_norm", "truncated_raw_norm")


def cosine(a, b):
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    return max(-1.0, min(1.0, dot / (math.hypot(*a) * math.hypot(*b))))


def progress(done, total):
    return {"partial": done < total, "completed_count": done, "remaining_indices": list(range(done, total))}


@dataclass
class Sweep:
    model: str
    names: list[str]
    items: list[dict]
    encoding: str
    budget: float | None
    vectors: bool
    references: list[TextInput] | None
    apply_mask_to_refs: bool = False
    shared: dict = field(init=False)

    def __post_init__(self):
        if len(set(self.names)) != len(self.items):
            raise Failure("invalid_input", "Sweep masks must have unique names")
        first = self.items[0]
        if not self.vectors and ("return_token_states_span" in first or first.get("return_layer_vectors")):
            raise Failure("invalid_input", "return_vectors=false excludes token states and layer vectors")
        if self.apply_mask_to_refs:
            if not self.references:
                raise Failure("invalid_input", "apply_mask_to_refs requires nonempty reference_texts")
            for item in self.items:
                mask = item.get("mask") or {}
                if mask.get("layout_id") or mask.get("rules"):
                    raise Failure("invalid_input", "apply_mask_to_refs accepts presets and head scales without rules or layout_id")
        self.baseline = None
        self.refs = []
        if not self.vectors or self.references is not None:
            # Preserve position and pooling interventions while removing just the mask.
            self.baseline = {k: first[k] for k in ("parts", "sections", "output_dim", "pool_span", "pooling_override", "position_ids",
                                                   "reset_span_positions", "pad_gemm_rows") if k in first}
            self.baseline["mask"] = None
            for text in self.references or []:
                ref = normalized_item(self.model, text)
                for k in ("output_dim", "pooling_override", "pad_gemm_rows"):
                    if k in first:
                        ref[k] = first[k]
                self.refs.append(ref)
        # Store the shared text once, even for 128 full-vector results.
        self.shared = {"formatted_text": first["parts"][0]["text"],
                       "dimension": first.get("output_dim", MODELS[self.model]["dimension"])}
        if self.refs:
            self.shared["reference_texts"] = [ref["parts"][0]["text"] for ref in self.refs]

    async def run(self, scheduler, append, *, job=None):
        background = job is not None
        loop = asyncio.get_running_loop()
        start = loop.time()
        hard = None if background else start + scheduler.sync_timeout
        budget = self.budget
        if not background:
            budget = scheduler.sync_timeout if budget is None else min(budget, scheduler.sync_timeout)
        # Leave a small margin for FastMCP to render the JSON response. The
        # worker has a separate hard deadline, so a short caller budget does
        # not repeatedly tear down the model or launch more work after return.
        cutoff = None if budget is None else start + budget - min(0.25, budget * 0.02)
        spans = RequestSpans()

        async def evaluate(item, estimate=0):
            if cutoff is not None and loop.time() + max(0.005, estimate) >= cutoff:
                raise TimeoutError
            async with asyncio.timeout_at(cutoff):
                result, = await scheduler.interactive(self.model, [item], deadline=hard, spans=spans,
                                                       background=background)
            if result.get("error", {}).get("code") == "deadline_exceeded":
                raise TimeoutError
            if "error" not in result and "resolved_spans" not in self.shared and item["parts"] == self.items[0]["parts"]:
                self.shared["token_count"] = result["token_count"]
                self.shared["resolved_spans"] = {k: result["resolved_spans"][k] for k in NAMES}
            return result

        async def compare(item):
            result = await evaluate(item)
            if "error" in result:
                error = result["error"]
                raise Failure(error["code"], error["message"], retryable=error["retryable"])
            return result

        async def reference_vectors(mask):
            # Hold only one condition's reference vectors alongside the native set.
            return [render_embedding(await compare({**ref, "mask": mask}), "float")["embedding"] for ref in self.refs]

        try:
            baseline = self.baseline
            if background and not self.vectors and "layer_probe_layers" in self.items[0]:
                baseline = {**baseline, "layer_probe_layers": self.items[0]["layer_probe_layers"]}
            native = await compare(baseline) if baseline else None
            need_native_refs = ((background and not self.vectors) or not self.apply_mask_to_refs
                                or any(not item.get("mask") for item in self.items))
            refs = await reference_vectors(None) if need_native_refs else []
            base = render_embedding(native, "float")["embedding"] if native else None
            if background and not self.vectors:
                job.set_native({**{k: native[k] for k in NORM_FIELDS if k in native},
                                "cos_vs_refs": [cosine(base, r) for r in refs],
                                "layer_probes": native.get("layer_probes", [])})
            estimate = 0
            measured = 0
            for i, item in enumerate(self.items):
                before = loop.time()
                if native and item == baseline:
                    result = native
                else:
                    result = await evaluate(item, estimate)
                row = {"index": i, "name": self.names[i]}
                condition_refs = refs
                if self.apply_mask_to_refs and item.get("mask") and "error" not in result:
                    try:
                        condition_refs = await reference_vectors(item["mask"])
                    except Failure as exc:
                        # A condition can be valid on the target but invalid on a short reference.
                        result = {"error": exc.info}
                if base is not None and "error" not in result:
                    vector = render_embedding(result, "float")["embedding"]
                    row["cos_vs_native"] = cosine(vector, base)
                    row["cos_vs_refs"] = [cosine(vector, ref) for ref in condition_refs]
                if result is not native and "error" not in result:
                    # Exclude the first measurement, which may include a cold load.
                    if measured:
                        estimate = (loop.time() - before) * 1.05
                    measured += 1
                if self.vectors or "error" in result:
                    row.update({k: v for k, v in render_embedding(result, self.encoding).items() if k != "formatted_text"})
                else:
                    for key in (*NORM_FIELDS, "mask_id", "rule_count", "resolved_spans", "layer_probes", "attention_stats"):
                        if key in result:
                            row[key] = result[key]
                if "resolved_spans" in row:
                    # Rule- and observation-specific ranges stay with their mask.
                    details = {k: v for k, v in row.pop("resolved_spans").items() if k not in NAMES}
                    if details:
                        row["resolved_spans"] = details
                append(row)
        except TimeoutError:
            return

    async def synchronous(self, scheduler):
        # Releasing the worker between masks must not admit unbounded numbers
        # of concurrent requests accumulating large observations in memory.
        if scheduler.sweep_slots + len(self.items) > MAX_SWEEP:
            raise Failure("queue_full", "The interactive sweep queue is full", retryable=True)
        rows = []
        scheduler.sweep_slots += len(self.items)
        try:
            await self.run(scheduler, rows.append)
        finally:
            scheduler.sweep_slots -= len(self.items)
        response = {**self.shared, "items": rows}
        if self.budget is not None or len(rows) < len(self.items):
            response.update(progress(len(rows), len(self.items)))
        return response


@dataclass
class SweepJob:
    model: str
    total: int
    job_id: str = field(default_factory=lambda: uuid4().hex)
    state: str = "queued"
    expires_at: float | None = None
    error: dict | None = None
    rows: list[bytes] = field(default_factory=list)
    size: int = 0
    vectors: bool = True
    native_summary: dict | None = None
    shared: dict = field(default_factory=dict)

    def reserve(self, size):
        if self.size + size > MAX_SWEEP_BYTES:
            raise Failure("result_limit", "Sweep result limit exceeded. Request fewer masks or observations.")
        self.size += size

    def set_native(self, summary):
        self.reserve(len(canonical(summary).encode()))
        self.native_summary = summary

    def append(self, row):
        data = canonical(row).encode()
        self.reserve(len(data))
        self.rows.append(data)

    def status(self):
        return {"job_id": self.job_id, "model": self.model, "state": self.state, "total": self.total,
                "expires_at": self.expires_at, **progress(len(self.rows), self.total),
                **({"native_summary": self.native_summary} if not self.vectors else {}),
                **({"error": self.error} if self.error else {})}


class SweepJobs:
    """Bounded, process-local results. No SQLite writes, extra workers or threads."""

    def __init__(self, ttl=DEFAULT_SWEEP_TTL):
        self.ttl = ttl
        self.jobs = {}
        self.task = None

    def status(self):
        return {"running": self.task is not None and not self.task.done(), "retained": len(self.jobs),
                "max_running": 1, "max_retained": MAX_RETAINED_SWEEPS, "ttl_sec": self.ttl,
                "max_result_bytes": MAX_SWEEP_BYTES, "target_page_bytes": MAX_PAGE_BYTES}

    def start(self, scheduler, sweep):
        if self.task is not None and not self.task.done():
            raise Failure("queue_full", "A mask sweep job is already running", retryable=True)
        if len(self.jobs) >= MAX_RETAINED_SWEEPS:
            raise Failure("storage_full", "Retained mask sweep job limit reached", retryable=True)
        job = SweepJob(sweep.model, len(sweep.items), vectors=sweep.vectors, shared=sweep.shared)
        job.reserve(len(canonical(job.shared).encode()))
        self.jobs[job.job_id] = job
        # Do not retain the submitting HTTP request or its cancellation context.
        self.task = asyncio.create_task(self._run(scheduler, sweep, job), context=Context())
        return job.status()

    async def _run(self, scheduler, sweep, job):
        job.state = "running"
        try:
            await sweep.run(scheduler, job.append, job=job)
            job.state = "completed" if len(job.rows) == job.total else "partial"
        except Failure as exc:
            job.state, job.error = "failed", exc.info
        except Exception:
            logger.exception("Background mask sweep failed")
            job.state, job.error = "failed", Failure("compute_error", "Mask sweep failed").info
        finally:
            job.expires_at = time.time() + self.ttl
            asyncio.get_running_loop().call_later(self.ttl, self.jobs.pop, job.job_id, None)

    def get(self, job_id, offset, limit, include_resolved_spans=True):
        job = self.jobs.get(job_id)
        if job is None or (job.expires_at is not None and time.time() >= job.expires_at):
            raise Failure("job_not_found", "No retained mask sweep with that ID")
        if offset > len(job.rows):
            raise Failure("invalid_input", "Offset exceeds completed_count")
        if limit > MAX_ASYNC_SWEEP or (limit > MAX_PAGE and (job.vectors or include_resolved_spans)):
            raise Failure("invalid_input", "limit above 32 requires return_vectors=false and include_resolved_spans=false")
        # Bound JSON expansion on repeated reads. A single large token state
        # item must still be retrievable, so allow it to occupy a page alone.
        rows = []
        size = 0
        for row in job.rows[offset:offset + limit]:
            item = json.loads(row)
            length = len(row)
            if not include_resolved_spans and "resolved_spans" in item:
                del item["resolved_spans"]
                length = len(canonical(item).encode())
            if rows and size + length > MAX_PAGE_BYTES:
                break
            rows.append(item)
            size += length
        end = offset + len(rows)
        more = end < len(job.rows) or job.state in ("queued", "running")
        shared = job.shared.copy()
        if not include_resolved_spans:
            shared.pop("resolved_spans", None)
        return {**job.status(), **shared, "items": rows, "next_offset": end if more else None}

    async def close(self):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
