"""One EmbeddingGemma 2 text forward over independently delimited ordered sequences."""

import base64
import math
import struct
from dataclasses import dataclass
from itertools import pairwise
from typing import Annotated, Literal

from contracts import (
    FULL_ATTENTION_LAYERS,
    MAX_TEXT_BYTES,
    MODELS,
    TEXT,
    Failure,
    StrictModel,
    check_count,
    digest,
    encode_f32,
)
from pydantic import Field, StrictBool, StrictInt
from similarity import project
from spans import TokenOffsets

MODEL = "embeddinggemma2"
SPEC = MODELS[MODEL]
MAX_SEQUENCES = 256
MAX_UNITS = 512
MAX_DEPTH = 64
MAX_PROBES = 32
MAX_REGIONS = 1024
MAX_JOB_REGIONS = 4096
MAX_JOB_SEQUENCES = 8192
SEQUENCES = Annotated[list[Annotated[list[TEXT], Field(min_length=1, max_length=MAX_DEPTH)]],
                      Field(min_length=1, max_length=MAX_SEQUENCES)]
SERIALIZATION = Literal["posix_absolute", "words"]
POOL = Literal["unit_sequence_mean", "token_mean"]
POOLS = Annotated[list[POOL], Field(min_length=1, max_length=2)]
COMPONENTS = Literal["none", "last", "all"]
LAYERS = Annotated[list[Annotated[StrictInt, Field(ge=0, lt=SPEC["layers"])]], Field(max_length=SPEC["layers"])]
EXPECTED = Annotated[StrictInt, Field(ge=1)]


class SequenceAttention(StrictModel):
    scope: Literal["all", "same_parent", "shared_prefix"] = "all"
    prefix_length: Annotated[StrictInt, Field(ge=1, le=MAX_DEPTH)] | None = None
    open_layers_0based: LAYERS = Field(default_factory=list)


class SequenceProbe(StrictModel):
    sequence: Annotated[StrictInt, Field(ge=0, lt=MAX_SEQUENCES, description="Original input index, before sorting.")]
    component: Annotated[StrictInt, Field(ge=0, lt=MAX_DEPTH)]
    char_span: Annotated[list[Annotated[StrictInt, Field(ge=0)]], Field(min_length=2, max_length=2)] | None = None
    layers_0based: LAYERS = Field(default_factory=list)


PROBES = Annotated[list[SequenceProbe], Field(max_length=MAX_PROBES)]


class SequenceSet(StrictModel):
    sequences: SEQUENCES
    serialization: SERIALIZATION = "posix_absolute"
    deduplicate: Literal["exact_sequence"] = "exact_sequence"
    canonicalize: StrictBool = True
    position_mode: Literal["reset_per_sequence"] = "reset_per_sequence"
    attention: SequenceAttention = Field(default_factory=SequenceAttention)
    expected_sequence_count: EXPECTED | None = None
    include_independent_components: StrictBool = False
    pooling: POOLS = Field(default_factory=lambda: ["unit_sequence_mean"])
    return_sequence_vectors: StrictBool = False
    return_component_vectors: COMPONENTS = "none"
    probes: PROBES = Field(default_factory=list)


def capabilities():
    return {
        "serialization": ["posix_absolute", "words"], "deduplicate": "exact_sequence",
        "position_mode": "reset_per_sequence", "scopes": ["all", "same_parent", "shared_prefix"],
        "full_layers_0based": list(FULL_ATTENTION_LAYERS[MODEL]), "sliding_radius": 512,
        "pooling": ["unit_sequence_mean", "token_mean"], "max_sequences": MAX_SEQUENCES,
        "max_units": MAX_UNITS, "max_components_per_sequence": MAX_DEPTH, "max_probes": MAX_PROBES,
        "max_regions": MAX_REGIONS, "max_tokens": SPEC["max_tokens"], "max_text_bytes": MAX_TEXT_BYTES,
        "max_job_sequences": MAX_JOB_SEQUENCES, "max_job_regions": MAX_JOB_REGIONS,
        "persistent_jobs": True, "independent_components": True, "expected_sequence_count": True,
    }


def validate_job_size(items):
    """Bound retained vector and ID counts before admitting a durable job."""
    sequences = regions = 0
    for item in items:
        if not isinstance(item, SequenceSet):
            continue
        rows = set(map(tuple, item.sequences))
        sequences += len(item.sequences)
        regions += len(item.pooling) + (len(rows) if item.return_sequence_vectors else 0)
        if item.return_component_vectors == "all":
            regions += sum(map(len, rows))
        if item.return_component_vectors == "last":
            regions += len(rows)
        if item.include_independent_components:
            regions += len({part for row in rows for part in row})
        regions += sum(1 + len(p.layers_0based) for p in item.probes)
    check_count("job_sequences", sequences, MAX_JOB_SEQUENCES)
    check_count("job_regions", regions, MAX_JOB_REGIONS)


def serialize(row, mode):
    words = mode == "words"
    for part in row:
        if "\x00" in part or not part.strip():
            raise Failure("invalid_input", "Components must contain text and cannot contain NUL")
        if words and any(c.isspace() for c in part):
            raise Failure("invalid_input", "Each word must be a single non-whitespace component")
        if not words and (part in (".", "..") or "/" in part or "\\" in part):
            raise Failure("invalid_input", "Use unambiguous POSIX components without separators, . or ..")
    return " ".join(row) if words else "/" + "/".join(row)


def unique_layers(layers):
    if len(set(layers)) != len(layers):
        raise Failure("invalid_input", "Layer numbers must be distinct")
    return sorted(layers)


@dataclass
class Plan:
    request: SequenceSet
    rows: list[tuple[str, ...]]
    mapping: list[int]
    spec: dict
    components: list[str]
    opened: list[int]

    @classmethod
    def make(cls, request):
        inputs = list(map(tuple, request.sequences))
        check_count("sequences", len(inputs), MAX_SEQUENCES, request.expected_sequence_count)
        rows = sorted(set(inputs)) if request.canonicalize else list(dict.fromkeys(inputs))
        index = {row: i for i, row in enumerate(rows)}
        mapping = [index[row] for row in inputs]
        a = request.attention
        if (a.scope == "shared_prefix") != (a.prefix_length is not None):
            raise Failure("invalid_input", "Provide prefix_length exactly for scope=shared_prefix")
        if a.prefix_length and any(len(row) < a.prefix_length for row in rows):
            raise Failure("invalid_input", "A sequence is shorter than prefix_length")
        if len(set(request.pooling)) != len(request.pooling):
            raise Failure("invalid_input", "Pooling methods must be distinct")
        for p in request.probes:
            if p.sequence >= len(inputs) or p.component >= len(inputs[p.sequence]):
                raise Failure("invalid_input", "Probe references a missing sequence or component")
            if p.char_span and not 0 <= p.char_span[0] < p.char_span[1] <= len(inputs[p.sequence][p.component]):
                raise Failure("invalid_input", "Probe char_span must lie inside its component")
            unique_layers(p.layers_0based)
        groups, labels = [], {}
        for row in rows:
            key = row[:-1] if a.scope == "same_parent" else row[:a.prefix_length or 0]
            groups.append(labels.setdefault(key, len(labels)))
        components = sorted({c for row in rows for c in row}) if request.include_independent_components else []
        check_count("units", len(rows) + len(components), MAX_UNITS)
        groups.extend(range(len(labels), len(labels) + len(components)))
        texts = [serialize(row, request.serialization) for row in rows] + components
        try:
            check_count("text_bytes", sum(len(text.encode()) for text in texts), MAX_TEXT_BYTES)
        except UnicodeEncodeError as exc:
            raise Failure("invalid_input", "Invalid Unicode in sequence set") from exc
        rank = {row: i for i, row in enumerate(sorted(rows))}
        ranks = [rank[row] for row in rows] + list(range(len(rows), len(texts)))
        spec = {"serialization": request.serialization, "position_mode": request.position_mode, "texts": texts,
                "ranks": ranks,
                "sequence_count": len(rows), "groups": groups, "scope": a.scope, "prefix_length": a.prefix_length}
        return cls(request, rows, mapping, spec, components, unique_layers(a.open_layers_0based))

    def metadata(self, layout):
        count, offsets, n = layout["token_count"], layout["offsets"], len(self.rows)
        a = self.request.attention
        if (len(offsets) != len(self.spec["texts"]) + 1 or offsets[0] != 0 or offsets[-1] != count or
                any(end - start < 3 for start, end in pairwise(offsets)) or
                len(layout["token_ids"]) != count or len(layout["piece_bytes"]) != count):
            raise ValueError("Misaligned sequence layout")
        return {
            "layout_id": layout["layout_id"], "set_id": digest([self.request.serialization, sorted(self.rows)]),
            "serialization": self.request.serialization, "deduplicate": self.request.deduplicate,
            "position_mode": self.request.position_mode, "canonicalize": self.request.canonicalize,
            "sequence_ids": [digest(row) for row in self.rows], "input_to_sequence": self.mapping,
            "input_count": len(self.mapping), "sequence_count": n, "unit_count": len(offsets) - 1,
            "token_count": count, "sequence_token_count": offsets[n], "max_tokens": layout["max_tokens"],
            "unit_spans": [[s, e] for s, e in pairwise(offsets)],
            "attention": {"scope": a.scope, "prefix_length": a.prefix_length, "group_ids": self.spec["groups"],
                          "open_layers_0based": self.opened,
                          "closed_layers_0based": sorted(set(range(SPEC["layers"])) - set(self.opened)),
                          "sliding_radius": 512, "full_layers_0based": list(FULL_ATTENTION_LAYERS[MODEL]),
                          "heads": "all", "rule_count": 0},
            "mask_id": digest([layout["layout_id"], self.opened]), "projection_rows": "per_sequence",
            "key_order": "canonical",
        }


def resolve(plan, layout, result, inspect):
    """Map local Unicode spans through the exact byte pieces for each sequence."""
    pieces, token_ids = layout["piece_bytes"], layout["token_ids"]
    components, positions, units = [], [], []
    independent = {name: i for i, name in enumerate(plan.components)}
    probe_ranges = [None] * len(plan.request.probes)
    for i, (start, end) in enumerate(result["unit_spans"]):
        text = plan.spec["texts"][i]
        if inspect:
            positions.extend(range(end - start))
            units.append({"index": i, "text": text, "bos": start, "eos": end - 1, "body": [start + 1, end - 1]})
        if i >= len(plan.rows):
            continue
        alignment = TokenOffsets(text, {
            "layout_id": layout["layout_id"], "token_count": end - start,
            "spans": [{"start": 1, "end": end - start - 1, "parts": [0]}], "piece_bytes": pieces[start:end],
        })

        def span(left, right, alignment=alignment, start=start):
            resolved = alignment.resolve({"char_span": [left, right]})
            return [start + resolved["start"], start + resolved["end"]]

        row, ranges, chars = plan.rows[i], [], []
        char = int(plan.request.serialization == "posix_absolute")
        for part in row:
            chars.append([char, char + len(part)])
            ranges.append(span(*chars[-1]))
            char += len(part) + 1
        components.append(ranges)
        if inspect:
            units[-1].update(component_spans=ranges, component_char_spans=chars)
        for j, p in enumerate(plan.request.probes):
            if plan.mapping[p.sequence] == i:
                lo, hi = chars[p.component]
                if p.char_span:
                    lo, hi = lo + p.char_span[0], lo + p.char_span[1]
                probe_ranges[j] = span(lo, hi)
    if independent:
        result["independent_names"] = plan.components
        result["component_to_independent"] = [[independent[name] for name in row] for row in plan.rows]
    if inspect:
        result.update(units=units, token_ids=token_ids, position_ids=positions,
                      tokens=[base64.b64decode(p, validate=True).decode("utf8", "backslashreplace") for p in pieces])
    if probe_ranges:
        result["probes"] = [{**p.model_dump(exclude_none=True), "sequence_index": plan.mapping[p.sequence], "span": r}
                            for p, r in zip(plan.request.probes, probe_ranges, strict=True)]
    return components


def regions(plan, result, components):
    """One reduction per distinct (stage, interval), even when probes overlap."""
    requested = {}
    req, n = plan.request, len(plan.rows)

    def add(span, layer=-1):
        requested.setdefault((layer, *span), len(requested))

    if req.return_sequence_vectors or "unit_sequence_mean" in req.pooling:
        for span in result["unit_spans"][:n]:
            add(span)
    for span in result["unit_spans"][n:]:
        add(span)
    if req.return_component_vectors != "none":
        contextual = result["contextual_components"] = []
        for i, row in enumerate(components):
            for j, span in enumerate(row):
                if req.return_component_vectors == "all" or j == len(row) - 1:
                    add(span)
                    contextual.append({"sequence_index": i, "component": j, "span": span})
    for probe in result.get("probes", []):
        add(probe["span"])
        for layer in probe["layers_0based"]:
            add(probe["span"], layer)
    check_count("regions", len(requested), MAX_REGIONS)
    return [{"layer": layer, "start": start, "end": end} for layer, start, end in requested]


def vector_result(norm, vector):
    return {"dimension": len(vector), "raw_norm": norm, "embedding": encode_f32(vector)}


def collect(plan, result, requested, value):
    """Projected pools are unit vectors. Hidden block outputs are unnormalized."""
    if (value["engine_version"] != result["engine_version"] or value["layout_id"] != result["layout_id"] or
            value["token_count"] != result["token_count"]):
        raise ValueError("Packed inference changed identity")
    pools = {}
    for region, row in zip(requested, value.get("layer_probes", []), strict=True):
        layer = region["layer"]
        width = SPEC["dimension" if layer == -1 else "state_dimension"]
        if row["layer"] != layer or row["dimension"] != width or row["encoding"] != "f32_base64":
            raise ValueError("Unexpected reduction shape")
        data = base64.b64decode(row["vector"], validate=True)
        if len(data) != 4 * width:
            raise ValueError("Invalid vector size")
        vector = struct.unpack(f"<{width}f", data)
        norm = math.hypot(*vector)
        if not math.isfinite(norm) or not math.isclose(norm, row["raw_norm"]):
            raise ValueError("Invalid pooled vector")
        entry = (vector_result(*project(vector, width)) if layer == -1 else
                 {"layer": layer, "dimension": width, "raw_norm": norm, "vector": row["vector"]})
        pools[layer, region["start"], region["end"]] = entry

    req, n = plan.request, len(plan.rows)
    aggregates = result["pooling"] = {}
    if req.return_sequence_vectors or "unit_sequence_mean" in req.pooling:
        rows = [pools[-1, *s] for s in result["unit_spans"][:n]]
        if req.return_sequence_vectors:
            result["sequence_vectors"] = rows
        if "unit_sequence_mean" in req.pooling:
            width = SPEC["dimension"]
            seqs = [struct.unpack(f"<{width}f", base64.b64decode(r["embedding"])) for r in rows]
            mean = [math.fsum(axis) / n for axis in zip(*seqs, strict=True)]
            aggregates["unit_sequence_mean"] = vector_result(*project(mean, width))
    if "token_mean" in req.pooling:
        if (len(value["embedding"]) != SPEC["dimension"] or not math.isfinite(value["raw_norm"]) or
                value["raw_norm"] <= 0 or not math.isclose(math.hypot(*value["embedding"]), 1, abs_tol=0.001)):
            raise ValueError("Invalid token mean")
        aggregates["token_mean"] = vector_result(value["raw_norm"], value["embedding"])
    if plan.components:
        result["independent_vectors"] = [pools[-1, *s] for s in result["unit_spans"][n:]]
    for component in result.get("contextual_components", []):
        component["projected"] = pools[-1, *component["span"]]
    for p in result.get("probes", []):
        p["projected"] = pools[-1, *p["span"]]
        p["block_outputs"] = [pools[layer, *p["span"]] for layer in p["layers_0based"]]
    result["encoding"] = "f32_base64"


async def evaluate_sequence_set(payload, identity, namespace, request, inspect):
    if identity["model"] != MODEL or identity["projector_sha256"] is not None:
        raise Failure("invalid_input", "Sequence sets require embeddinggemma2 text")
    plan = Plan.make(SequenceSet.model_validate(payload))
    body = {"max_tokens": SPEC["max_tokens"], "layout_namespace": namespace, "sequence_set": plan.spec}
    layout = await request({**body, "include_piece_bytes": True}, True)
    check_count("token_count", layout["token_count"], layout["max_tokens"])
    result = {**identity, **plan.metadata(layout), "inference_count": 0}
    components = resolve(plan, layout, result, inspect)
    if not inspect:
        requested = regions(plan, result, components)
        value = await request({**body, "layout_id": layout["layout_id"],
                               "pool_span": {"start": 0, "end": result["sequence_token_count"]},
                               "open_layers": plan.opened, "regions": requested}, False)
        result["inference_count"] += 1
        collect(plan, result, requested, value)
    return result
