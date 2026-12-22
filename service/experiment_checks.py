"""Public MCP regression and text attention experiments (run via verify.py)."""
import base64
from functools import partial
from hashlib import sha256
import json
import math
import struct
import time

from contracts import ASSET_LOCK, MODELS, ROOT, digest


def span(start, end):
    return [start, end]


def edge(action, q, k, *, layers="all", heads="all"):
    return {"action": action, "query": q, "key": k, "layers": layers, "heads": heads}


def positions(start, end):
    return {"kind": "range", "start": start, "end": end}


def delta(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def unpack(result):
    states = result["token_states"]
    assert states["encoding"] == "f32_base64"
    size = (states["end"] - states["start"]) * states["dimension"]
    data = base64.b64decode(states["data"], validate=True)
    flat = struct.unpack(f"<{size}f", data)
    assert all(math.isfinite(x) for x in flat) and any(flat)
    return flat


def real_embedding(result, model):
    assert "error" not in result, result.get("error")
    assert result["dimension"] == MODELS[model]["dimension"]
    assert result["model"] == model and result["raw_norm"] > 0 and math.isfinite(result["raw_norm"])
    if result["encoding"] == "float":
        v = result["embedding"]
    else:
        v = struct.unpack(f"<{result['dimension']}f", base64.b64decode(result["embedding"], validate=True))
    assert len(v) == result["dimension"] and abs(math.hypot(*v) - 1) < 1e-5
    return v


async def check_legacy(invoke, model, text, old):
    previous = await invoke("inspect_input", model=model, input=text)
    assert "tokens" not in previous and "token_ids" not in previous
    layout = await invoke("inspect_input", model=model, input=text, include_tokens=True)
    assert layout["layout_id"] == previous["layout_id"] != old["layout_id"]
    for key in ("spans", "token_count", "model_sha256"):
        assert old[key] == layout[key] == previous[key], (model, key, layout[key], old[key])
    n = layout["token_count"]
    assert n == len(layout["tokens"]) == len(layout["token_ids"])
    assert all(type(t) is int and t >= 0 for t in layout["token_ids"])
    assert all(isinstance(t, str) for t in layout["tokens"])
    if model == "embeddinggemma2":
        assert (layout["tokens"][0], layout["tokens"][-1]) == ("<bos>", "<eos>")
        assert (layout["token_ids"][0], layout["token_ids"][-1]) == (2, 1)
    rule = edge("block", positions(n - 1, n), positions(0, 1), layers=[0], heads=[0])
    mask = {"layout_id": layout["layout_id"], "rules": [rule]}
    plain, masked = (await invoke("embed_batch", model=model, encoding="f32_base64",
                                  inputs=[text, {"input": text, "mask": mask}]))["items"]
    for result in (plain, masked):
        real_embedding(result, model)
    assert plain["mask_id"] is None
    assert masked["mask_id"] == digest([layout["layout_id"], {"rules": [rule]}])
    assert all(r["layout_id"] == layout["layout_id"] and r["model_sha256"] == old["model_sha256"]
               for r in (plain, masked))
    hashes = [sha256(base64.b64decode(r["embedding"])).hexdigest() for r in (plain, masked)]
    assert hashes == old["vectors"], (model, "v1 float32 vector digests", hashes, old["vectors"])
    for r, options in [(plain, {}), (masked, {"mask": mask})]:
        single = await invoke("embed", model=model, input=text, **options)
        assert delta(real_embedding(single, model), real_embedding(r, model)) == 0
    assert plain["embedding"] != masked["embedding"]
    return layout, plain, masked


async def check_presets(invoke, model, text, layout, plain, masked):
    patterns = ["native", "causal", "reverse_causal", "self_only", "hollow", "drop_bos", "drop_eos", "window"]
    masks = [{"name": p, "mask": {"preset": p, **({"window_size": 1} if p == "window" else {})}} for p in patterns]
    n = layout["token_count"]
    started = time.monotonic()
    sweep = await invoke("embed_mask_sweep", model=model, input=text, masks=masks, attention_stats=True,
                         return_token_states_span=span(1, 3), encoding="f32_base64")
    elapsed = time.monotonic() - started
    rows = sweep["items"]
    assert [item["name"] for item in rows] == patterns
    assert [item["index"] for item in rows] == list(range(len(patterns)))
    for r in rows:
        real_embedding(r, model)
        assert r["layout_id"] == layout["layout_id"]
        assert r["token_states"]["dimension"] == MODELS[model]["state_dimension"]
        assert len(unpack(r)) == 2 * r["token_states"]["dimension"]
        assert len(r["attention_stats"]) == MODELS[model]["layers"] * MODELS[model]["heads"]
        for h in r["attention_stats"]:
            assert 0 <= h["mean_entropy"] <= math.log(n) + 1e-5
            assert all(0 <= h[k] <= 1.00001 for k in ("mean_first", "mean_last", "mean_self"))
            assert h["mean_bos"] in (None, h["mean_first"]) and h["mean_eos"] in (None, h["mean_last"])
            if model == "embeddinggemma2":
                assert h["mean_bos"] == h["mean_first"] and h["mean_eos"] == h["mean_last"]
            if model == "qwen3":
                assert h["mean_bos"] is None
            if r["name"] == "self_only":
                assert h["mean_self"] == 1 and h["mean_entropy"] == 0
                assert abs(h["mean_first"] - 1/n) < 1e-7 and abs(h["mean_last"] - 1/n) < 1e-7
            if r["name"] == "hollow":
                assert h["mean_self"] == 0
            if r["name"] in ("causal", "drop_eos"):
                assert h["mean_last"] <= 1/n + 1e-6
            if r["name"] in ("reverse_causal", "drop_bos"):
                assert h["mean_first"] <= 1/n + 1e-6
    assert len({item["mask_id"] for item in rows}) == len(patterns)
    by_name = {item["name"]: item for item in rows}
    assert rows[0]["mask_id"] is None and rows[0]["embedding"] == plain["embedding"]
    assert rows[0]["raw_norm"] == plain["raw_norm"]
    all_tokens = {"kind": "all"}
    manual = [edge("block", all_tokens, all_tokens)]
    manual += [edge("allow", positions(i, i+1), positions(i, i+1)) for i in range(n)]
    explicit = await invoke("embed", model=model, input=text, mask={"layout_id": layout["layout_id"], "rules": manual},
                            return_token_states_span=span(1, 3))
    reference = by_name["self_only"]
    equality = delta(real_embedding(explicit, model), real_embedding(reference, model))
    assert equality <= 1e-6 and delta(unpack(explicit), unpack(reference)) <= 1e-6
    assert explicit["raw_norm"] == reference["raw_norm"]
    check_rules = [edge("block", positions(n-1, n), positions(0, 1), layers=[0], heads=[0])]
    mask_v1 = {"layout_id": layout["layout_id"], "preset": "native", "rules": check_rules}
    batch = await invoke("embed_batch", model=model, inputs=[
        {"input": text, "mask": mask_v1},
        {"input": text, "mask": {"preset": "window", "window_size": 0}},
        {"input": text, "mask": {"preset": "window", "window_size": 1}},
        {"input": text, "mask": {"preset": "self_only", "heads": [MODELS[model]["heads"]]}},
        {"input": text, "mask": {"preset": "self_only", "layers": [MODELS[model]["layers"]]}},
        {"input": text, "pool_span": span(n, n+1)},
        {"input": text, "return_token_states_span": span(2, 2)},
        {"input": text, "mask": {"preset": "self_only", "rules": [edge("block", all_tokens, all_tokens)]}},
        {"input": text, "mask": {"preset": "self_only", "layout_id": "0" * 64}},
        text,
    ], encoding="f32_base64")
    native, zero, one, *bad, restored = batch["items"]
    # A head-specific plane can expire at layer 0. A shared plane must
    # survive all layers even when both graphs have the same node count.
    assert (native["mask_id"], native["embedding"]) == (masked["mask_id"], masked["embedding"])
    for actual, expected in ((zero, reference), (one, by_name["window"])):
        assert actual["embedding"] == expected["embedding"], (
            model, expected["name"], actual["raw_norm"], expected["raw_norm"],
            delta(real_embedding(actual, model), real_embedding(expected, model)),
            actual["mask_id"], expected["mask_id"])
    assert zero["mask_id"] != one["mask_id"]
    assert all(r["error"]["code"] == "invalid_input" for r in bad), bad
    assert restored["embedding"] == plain["embedding"] and restored["mask_id"] is None
    return {"presets": patterns, "self_only_max_abs_error": equality, "sweep_seconds_with_observations": round(elapsed, 4),
            "stat_rows_per_mask": len(reference["attention_stats"]), "hidden_width": reference["token_states"]["dimension"]}


async def check_pooling(invoke, model, text, layout, plain):
    n = layout["token_count"]
    batch = await invoke("embed_batch", model=model, inputs=[
        text, {"input": text, "pool_span": span(n - 1, n), "return_token_states_span": None},
        {"input": text, "pool_span": span(0, n), "attention_stats": True},
    ], pool_span=span(1, n - 1), return_token_states_span=span(0, n))
    selected, last, full = batch["items"]
    for row in batch["items"]:
        real_embedding(row, model)
        assert row["pooling"] == "mean"
    assert "token_states" not in last and "attention_stats" not in selected and "attention_stats" in full
    assert selected["pool_span"] == span(1, n-1) and selected["token_states"] == full["token_states"]
    expected = last if MODELS[model]["pooling"] == "last" else full
    native_error = delta(real_embedding(plain, model), expected["embedding"])
    assert native_error < 1e-5 and math.isclose(plain["raw_norm"], expected["raw_norm"], rel_tol=1e-5)
    if model != "embeddinggemma2":  # EmbeddingGemma 2 projects the captured hidden rows before pooling.
        v = unpack(selected)
        d = selected["dimension"]
        mean = [math.fsum(v[j*d+i] for j in range(1, n-1)) / (n-2) for i in range(d)]
    else:
        # Reconstruct the projected mean from independently pooled halves.
        halves = [span(1, n//2), span(n//2, n-1)]
        result = await invoke("embed_batch", model=model, inputs=[{"input": text, "pool_span": s} for s in halves])
        left, right = result["items"]
        weights = [(s[1] - s[0]) * r["raw_norm"] / (n-2)
                   for s, r in zip(halves, (left, right), strict=True)]
        mean = [weights[0] * x + weights[1] * y
                for x, y in zip(real_embedding(left, model), real_embedding(right, model), strict=True)]
    norm = math.hypot(*mean)
    assert math.isclose(norm, selected["raw_norm"], rel_tol=1e-5)
    span_error = delta([x / norm for x in mean], selected["embedding"])
    assert span_error < 1e-5
    assert delta(selected["embedding"], last["embedding"]) > 1e-5
    return {"native_pooling_max_abs_error": native_error, "native_raw_norm": plain["raw_norm"],
            "selected_pooling_max_abs_error": span_error, "selected_raw_norm_abs_error": abs(norm - selected["raw_norm"])}


async def check_leak(invoke):
    """Partition the entire layout: otherwise an unmasked BOS/EOS could relay A to B."""
    model = "embeddinggemma2"
    texts = ["red apples. The cat sleeps near the window.", "blue apples. The cat sleeps near the window."]
    layouts = [await invoke("inspect_input", model=model, input=t, include_tokens=True) for t in texts]
    ids = [layout["token_ids"] for layout in layouts]
    assert len(ids[0]) == len(ids[1]) and ids[0] != ids[1]
    split = 1 + max(i for i, pair in enumerate(zip(*ids, strict=True)) if pair[0] != pair[1])
    n = len(ids[0])
    assert ids[0][split:] == ids[1][split:] and n - split >= 3
    rule = edge("block", positions(split, n), positions(0, split))
    masks = [{"layout_id": layout["layout_id"], "rules": [rule]} for layout in layouts]
    b = span(split, n)

    async def pair(conditions, capture, inputs=texts):
        items = [{"input": text, "mask": mask} for text, mask in zip(inputs, conditions, strict=True)]
        left, right = (await invoke("embed_batch", model=model, inputs=items,
                                   pool_span=capture, return_token_states_span=capture))["items"]
        for item in (left, right):
            real_embedding(item, model)
            assert item["pool_span"] == capture
            assert [item["token_states"][k] for k in ("start", "end")] == capture
        return {"states": delta(unpack(left), unpack(right)),
                "pooled": delta(left["embedding"], right["embedding"]),
                "raw_norm": abs(left["raw_norm"] - right["raw_norm"])}
    native = await pair([None, None], b)
    blocked = await pair(masks, b)
    changed_a = await pair(masks, span(0, split))
    reopened = await pair([{**mask, "rules": [rule, {**rule, "layers": [23], "action": "allow"}]}
                           for mask in masks], b)
    # Change only B with the same block in place. A must still be able to read B.
    other_b = texts[0].replace("cat", "dog")
    third = await invoke("inspect_input", model=model, input=other_b, include_tokens=True)
    assert len(third["token_ids"]) == n and third["token_ids"][:split] == ids[0][:split]
    assert third["token_ids"][split:] != ids[0][split:]
    reverse = await pair([masks[0], {"layout_id": third["layout_id"], "rules": [rule]}],
                         span(0, split), [texts[0], other_b])
    assert reverse["states"] > 1e-5 and reverse["pooled"] > 1e-5
    assert native["states"] > 1e-5 and native["pooled"] > 1e-5 and changed_a["states"] > 1e-5
    assert reopened["states"] > 1e-5 and reopened["pooled"] > 1e-5
    assert blocked["states"] <= 1e-5 and blocked["pooled"] <= 1e-5, blocked
    assert blocked["raw_norm"] <= 1e-5
    print(f"{MODELS[model]['name']} B -> A blocked: {blocked}; native: {native}", flush=True)
    return {"texts": texts, "token_ids": ids, "a": span(0, split), "b": b,
            "layers": "all", "heads": "all", "tolerance": 1e-5, "native_max_abs": native,
            "blocked_max_abs": blocked, "reopened_layer_23_max_abs": reopened,
            "changed_a_states_max_abs": changed_a["states"], "changed_b_text": other_b,
            "reverse_path_a_reads_b_max_abs": reverse}


async def check_scope(invoke, text, layout):
    layers, heads = [5, 11, 17, 23], [1, 3]
    scoped = {"preset": "self_only", "layers": layers, "heads": heads}
    all_tokens = {"kind": "all"}
    override = edge("allow", all_tokens, all_tokens, layers=[5], heads=[3])
    masks = [scoped, {**scoped, "layers": [23, 5, 5, 17, 11], "heads": [3, 1]},
             {**scoped, "rules": [override]}, {"preset": "native"}]
    rows = (await invoke("embed_batch", model="embeddinggemma2", attention_stats=True,
                         inputs=[{"input": text, "mask": m} for m in masks]))["items"]
    for row in rows:
        real_embedding(row, "embeddinggemma2")
    a, b, c, native = rows
    assert a["mask_id"] == b["mask_id"] and a["embedding"] == b["embedding"]
    assert c["mask_id"] != a["mask_id"] and c["embedding"] != a["embedding"]
    assert a["embedding"] != native["embedding"]
    for r in (a, c):
        for h, original in zip(r["attention_stats"], native["attention_stats"], strict=True):
            key = h["layer"], h["head"]
            if h["layer"] in layers and h["head"] in heads and not (r is c and key == (5, 3)):
                assert h["mean_self"] == 1 and h["mean_entropy"] == 0
            elif h["layer"] <= 5:
                assert h == original, (h, original)
    # Override a single self-only edge by raw position. Only head 1 can use this new key.
    allow = edge("allow", positions(0, 1), positions(1, 2), layers=[5], heads=[1])
    edited = await invoke("embed", model="embeddinggemma2", input=text, attention_stats=True,
                          mask={**scoped, "layout_id": layout["layout_id"], "rules": [allow]})
    assert edited["attention_stats"][5 * 4 + 1]["mean_self"] < 1
    assert edited["attention_stats"][5 * 4 + 3]["mean_self"] == 1
    return {"layers": layers, "heads": heads, "override_head": [5, 3], "raw_range_override": [5, 1]}


async def check_text_experiments(session, call):
    invoke = partial(call, session)
    tools = {t.name: t for t in (await session.list_tools()).tools}
    for name in ("inspect_input", "embed", "embed_batch", "embed_mask_sweep"):
        schema = tools[name].inputSchema
        fields = {"include_tokens"} if name == "inspect_input" else {"pool_span", "return_token_states_span", "attention_stats"}
        assert fields <= schema["properties"].keys()
        assert tools[name].annotations.readOnlyHint and "model" in schema["required"]
    status = await invoke("runtime_status")
    assert status["idle_limit_seconds"] == 1200 and status["min_available_mib"] == 3072
    catalog = (await invoke("list_models"))["models"]
    for entry in catalog:
        assert entry["state_dimension"] == MODELS[entry["id"]]["state_dimension"]
        assert entry["text_experiments"]["max_sweep"] == 32 and entry["text_experiments"]["attention_stats"]
        assert len(entry["attention_rules"]["text_presets"]) == 8
    fixture = json.loads((ROOT / "fixtures/embedding-mcp-v1.json").read_text())
    text = fixture["input"]
    evidence = {"legacy_version": fixture["version"], "models": {}, "idle_limit_seconds": status["idle_limit_seconds"]}
    # Resolve the original measurements by weights, independent of public ID changes.
    by_hash = {entry["model_sha256"]: entry for entry in fixture["models"].values()}
    assert len(by_hash) == len(MODELS)
    for model in MODELS:
        old = by_hash[ASSET_LOCK["groups"][model][0]["sha256"]]
        layout, plain, masked = await check_legacy(invoke, model, text, old)
        print(f"{model}: token layout and float32 digests matched, new IDs verified", flush=True)
        worker = (await invoke("runtime_status"))["pid"]
        presets = await check_presets(invoke, model, text, layout, plain, masked)
        pooling = await check_pooling(invoke, model, text, layout, plain)
        assert (await invoke("runtime_status"))["pid"] == worker
        evidence["models"][model] = {"legacy_vectors_identical": True, "regenerated_layout_verified": True,
                                     "tokens": layout["tokens"], "token_ids": layout["token_ids"], **presets, **pooling}
        print(f"{model}: presets, states, statistics and pooling passed", flush=True)
        if model == "embeddinggemma2":
            evidence["scope"] = await check_scope(invoke, text, layout)
            evidence["embeddinggemma2_leak"] = await check_leak(invoke)
        if model == "minilm":
            masks = [{"name": f"scope-{i}", "mask": {"preset": "self_only", "layers": [i//12], "heads": [i%12]}}
                     for i in range(32)]
            before = time.monotonic()
            sweep = await invoke("embed_mask_sweep", model=model, input=text, masks=masks, encoding="f32_base64")
            evidence["minilm_32_masks_seconds"] = round(time.monotonic() - before, 4)
            assert len(sweep["items"]) == 32 and len({r["mask_id"] for r in sweep["items"]}) == 32
            for r in sweep["items"]:
                real_embedding(r, model)
    await invoke("embed_mask_sweep", model="minilm", input=text, masks=masks + masks[:1], error="masks")
    await invoke("embed_mask_sweep", model="minilm", input=text, masks=[masks[0]] * 2, error="unique")
    await invoke("embed_mask_sweep", model="minilm", input=text, masks=masks,
                 return_token_states_span=span(0, 65), error="2048")
    for bad in ({"preset": "window"}, {"preset": "self_only", "window_size": 3},
                {"preset": "other"}, {"preset": "native", "heads": [0]}, {"preset": "causal", "layers": [-1]}):
        await invoke("embed", model="minilm", input=text, mask=bad, error="mask")
    return evidence
