"""Acceptance checks through the public MCP schemas on the pinned ARM64 models."""
import base64
from functools import partial
import math
import struct
import time

from contracts import MODELS
from experiment_checks import delta, real_embedding, unpack


def pair(name, query, key):
    return {"name": name, "query_span": query, "key_span": key}


def named(name, mask):
    return {"name": name, "mask": mask}


def similarity(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True)) / (math.hypot(*x) * math.hypot(*y))


async def check_bias(invoke, model):
    text = "A bank is beside the river bank."
    layout = await invoke("inspect_input", input=text, model=model)
    n = layout["token_count"]
    # On Qwen3, head 1 assigns under 1e-8 to this edge. Use a head where
    # the change remains observable after the quantized output path.
    head = 10 if model == "qwen3" else 1
    focus = {"layers": [0], "heads": [head], "query": [n - 1, n], "key": [1, 2]}

    def edit(name, *rules):
        return named(name, {"layout_id": layout["layout_id"], "rules": [{**focus, **rule} for rule in rules]})

    masks = [named("native", {}), edit("zero", {"bias": 0}), edit("hard", {"action": "block"}),
             edit("negative", {"bias": -1e9}), edit("soft", {"action": "bias", "bias": -2.0}),
             edit("positive", {"bias": 3}), edit("sum", {"bias": -1}, {"bias": -1}),
             edit("closed", {"action": "block"}, {"bias": 3})]
    pairs = [pair("all", [0, n], [0, n]), pair("first", [0, n], [0, 1]),
             pair("target", focus["query"], focus["key"])]
    rows = (await invoke("embed_mask_sweep", model=model, input=text, masks=masks, span_pairs=pairs,
                         attention_stats=True, encoding="f32_base64"))["items"]
    assert len(rows) == len(masks)
    for r in rows:
        real_embedding(r, model)
        for h in r["attention_stats"]:
            mass = h["span_mass"]
            assert all(0 <= x <= 1 for x in mass.values())
            assert mass["all"] == 1 and abs(mass["first"] - h["mean_first"]) < 1e-7
    native, zero, hard, negative, soft, positive, summed, closed = rows
    for a, b in ((native, zero), (hard, negative), (hard, closed), (soft, summed)):
        assert a["embedding"] == b["embedding"] and a["attention_stats"] == b["attention_stats"], (model, a["name"])
    masses = {r["name"]: r["attention_stats"][head]["span_mass"]["target"] for r in rows}
    p = masses["native"]
    assert 0 == masses["hard"] < masses["soft"] < p < masses["positive"] <= 1, (model, masses)
    assert soft["embedding"] not in (native["embedding"], hard["embedding"])
    for key, bias in (("soft", -2), ("positive", 3)):
        expected = p * math.exp(bias) / (1 + p * math.expm1(bias))
        assert abs(masses[key] - expected) < 3e-6, (model, masses, expected)
    for h in range(MODELS[model]["heads"]):
        if h != head:
            assert native["attention_stats"][h] == soft["attention_stats"][h]
    only = await invoke("embed", input=text, model=model, span_pairs=pairs)
    assert all(set(r) == {"layer", "head", "span_mass"} for r in only["attention_stats"])
    assert [r["span_mass"] for r in only["attention_stats"]] == [r["span_mass"] for r in native["attention_stats"]]
    return {"input": text, "selected": focus, "mass": masses, "all_key_mass": 1.0,
            "heads_checked": len(only["attention_stats"]), "zero_equals_native": True, "minus_1e9_equals_block": True,
            "soft_embedding_delta": delta(real_embedding(soft, model), real_embedding(native, model))}


async def check_offsets(invoke, model):
    phrase = "川のバンク沿い"
    text = phrase + "に立つ。" + phrase + "を歩く。"
    start = text.index(phrase, 1)
    query = {"match_text": phrase, "occurrence": 1}
    key = {"char_span": [0, 1]}
    char = {"char_span": [start, start + len(phrase)]}
    mask = {"rules": [{"action": "block", "query": query, "key": key, "heads": [1]}]}
    result = await invoke("embed", model=model, input=text, mask=mask, pool_span=query,
                          return_token_states_span=char, span_pairs=[pair("blocked", char, key)])
    resolved = result["resolved_spans"]
    span = resolved["pool_span"]
    assert span == resolved["return_token_states_span"] == resolved["rules"][0]["query"]
    assert span == resolved["span_pairs"][0]["query_span"]
    assert all(r["span_mass"]["blocked"] == 0 for r in result["attention_stats"] if r["head"] == 1)
    # Independent token boundaries include the last piece even if it also covers the next character.
    expected = {"embeddinggemma2": [8, 13], "qwen3": [10, 16], "minilm": [11, 17], "e5": [11, 17]}
    assert span == expected[model], (model, span)
    manual = {"layout_id": result["layout_id"], "rules": [{"action": "block", "heads": [1],
               "query": span, "key": resolved["rules"][0]["key"]}]}
    direct = await invoke("embed", model=model, input=text, mask=manual, pool_span=span, return_token_states_span=span)
    assert direct["embedding"] == result["embedding"] and direct["token_states"] == result["token_states"]
    assert direct["mask_id"] == result["mask_id"]
    await invoke("embed", model=model, input=text, mask={"rules": manual["rules"]}, error="layout_id")
    await invoke("embed", model=model, input=text, mask={**mask, "layout_id": "0" * 64}, error="layout_id")
    await invoke("embed", model=model, input=text, pool_span={"match_text": phrase, "occurrence": 2}, error="occurrence")
    await invoke("embed", model=model, input=text, pool_span={"char_span": [0, 100]}, error="char_span")
    emoji_text = "A bank is not a river bank. 🌸"
    emoji = await invoke("embed", model=model, input=emoji_text, pool_span={"match_text": "🌸"})
    emoji_range = emoji["resolved_spans"]["pool_span"]
    if model == "qwen3":
        assert emoji_range == [8, 11], emoji_range
    return {"text": text, "chars": char["char_span"], "tokens": span, "emoji_tokens": emoji_range,
            "manual_identical": True}


def reduce_rows(rows, method):
    if method == "first":
        return rows[0]
    if method == "last":
        return rows[-1]
    if method == "max":
        return [max(col) for col in zip(*rows, strict=True)]
    return [math.fsum(col) / len(col) for col in zip(*rows, strict=True)]


def probe_vector(probe):
    assert probe["encoding"] == "f32_base64"
    raw = struct.unpack(f"<{probe['dimension']}f", base64.b64decode(probe["vector"], validate=True))
    assert math.isclose(math.hypot(*raw), probe["raw_norm"], rel_tol=1e-10)
    return raw


async def check_trajectory(invoke, model):
    text = "The cat sleeps near the window."
    n = (await invoke("inspect_input", model=model, input=text))["token_count"]
    layers = [5, 11, 17, 23] if model == "embeddinggemma2" else [0, MODELS[model]["layers"] - 1]
    methods = ["mean", "last", "first", "max"]
    inputs = [{"input": text, "pool_span": [i, i+1]} for i in range(1, 4)]
    inputs += [{"input": text, "pooling_override": method} for method in methods]
    rows = (await invoke("embed_batch", model=model, inputs=inputs, pool_span=[1, 4],
                         layer_probe_layers=layers, return_layer_vectors=True))["items"]
    projected = [[x * r["raw_norm"] for x in real_embedding(r, model)] for r in rows[:3]]
    errors = {}
    for r, method in zip(rows[3:], methods, strict=True):
        assert r["pooling"] == method and [p["layer"] for p in r["layer_probes"]] == layers
        expected = reduce_rows(projected, method)
        actual = [x * r["raw_norm"] for x in real_embedding(r, model)]
        err = delta(expected, actual)
        assert err < 1e-4, (model, method, err)
        errors[method] = err
        for j, probe in enumerate(r["layer_probes"]):
            expected = reduce_rows([probe_vector(x["layer_probes"][j]) for x in rows[:3]], method)
            assert delta(probe_vector(probe), expected) < 1e-5
            assert probe["dimension"] == MODELS[model]["state_dimension"]
    native = await invoke("embed", model=model, input=text)
    observed = await invoke("embed", model=model, input=text, layer_probe_layers=layers)
    assert observed["embedding"] == native["embedding"] and "token_states" not in observed
    assert all("vector" not in p for p in observed["layer_probes"])
    assert observed["pooling"] == MODELS[model]["pooling"]
    selected = await invoke("embed", model=model, input=text, pooling_override=MODELS[model]["pooling"])
    assert delta(native["embedding"], selected["embedding"]) < 1e-5
    if model in ("e5", "minilm"):
        await invoke("embed", model=model, input=text, position_ids=list(range(n)), error="absolute")
    else:
        identity = await invoke("embed", model=model, input=text, position_ids=list(range(n)))
        zero = await invoke("embed", model=model, input=text, position_ids=[0] * n)
        assert identity["embedding"] == native["embedding"] != zero["embedding"]
        await invoke("embed", model=model, input=text, position_ids=list(range(n - 1)), error="position_ids")
        if model == "qwen3":
            reversed_positions = await invoke("embed", model=model, input=text, position_ids=list(reversed(range(n))),
                                              span_pairs=[pair("future", [0, 1], [1, n])])
            assert all(row["span_mass"]["future"] == 0 for row in reversed_positions["attention_stats"])
    return {"input": text, "probe_norms": observed["layer_probes"], "pooling_max_abs_errors": errors}


async def check_rope(invoke):
    model = "embeddinggemma2"
    texts = ["red apples. The cat sleeps near the window.", "the green fruit on the desk. The cat sleeps near the window."]
    layouts = [await invoke("inspect_input", model=model, input=text, include_tokens=True) for text in texts]
    starts = [layout["tokens"].index(" The") for layout in layouts]
    assert starts[0] != starts[1]
    assert layouts[0]["token_ids"][starts[0]:] == layouts[1]["token_ids"][starts[1]:]
    inputs = []
    for start, text, layout in zip(starts, texts, layouts, strict=True):
        n = layout["token_count"]
        b = [start, n]
        mask = {"layout_id": layout["layout_id"], "rules": [{"action": "block", "query": b, "key": [0, start]}]}
        item = {"input": text, "mask": mask, "pool_span": b, "return_token_states_span": b}
        positions = list(range(start)) + list(range(n - start))
        inputs.extend([item, {**item, "reset_span_positions": b}, {**item, "position_ids": positions}])
    a, ar, ap, b, br, bp = (await invoke("embed_batch", model=model, inputs=inputs))["items"]
    for x, y in ((ar, ap), (br, bp)):
        assert x["embedding"] == y["embedding"] and x["position_ids"] == y["position_ids"]
        assert x["token_states"] == y["token_states"]
        assert x["dimension"] == 768 and x["token_states"]["dimension"] == 512

    def compare(left, right):
        return {"embedding": delta(left["embedding"], right["embedding"]), "states": delta(unpack(left), unpack(right)),
                "raw_norm": abs(left["raw_norm"] - right["raw_norm"])}

    reset = compare(ap, bp)
    assert max(reset.values()) < 1e-5, reset
    return {"texts": texts, "token_counts": [layout["token_count"] for layout in layouts], "starts": starts,
            "suffix_ids": layouts[0]["token_ids"][starts[0]:], "blocked_max_abs": compare(a, b),
            "blocked_reset_max_abs": reset, "reset_matches_explicit": True}


async def check_summary(invoke, model):
    text = "The river bank is a popular spot."
    masks = [named("native", {}), named("self", {"preset": "self_only"}), named("window", {"preset": "window", "window_size": 2})]
    references = ["The river flows.", "I deposited cash at a bank."]
    args = dict(model=model, input=text, masks=masks, pool_span=[1, 4], pooling_override="last", encoding="f32_base64")
    full = (await invoke("embed_mask_sweep", **args))["items"]
    compact = (await invoke("embed_mask_sweep", **args, return_vectors=False, reference_texts=references))["items"]
    ref = (await invoke("embed_batch", model=model, inputs=references, pooling_override="last"))["items"]
    errors = []
    for a, b in zip(full, compact, strict=True):
        assert "embedding" not in b and "encoding" not in b and b["raw_norm"] == a["raw_norm"]
        assert b["resolved_spans"] == {"pool_span": [1, 4]}
        v = real_embedding(a, model)
        errors.append(abs(b["cos_vs_native"] - similarity(v, real_embedding(full[0], model))))
        errors.extend(abs(score - similarity(v, r["embedding"])) for score, r in zip(b["cos_vs_refs"], ref, strict=True))
    assert max(errors) < 1e-12, errors
    return {"input": text, "references": references, "max_cosine_error": max(errors), "items": compact}


async def check_sweep_jobs(invoke, until):
    model = "embeddinggemma2"
    text = "A river bank is a place beside water."
    masks = [named(f"L{i//4}-H{i%4}", {"preset": "self_only", "layers": [i//4], "heads": [i%4]}) for i in range(96)]
    options = dict(model=model, input=text, masks=masks[:32], return_vectors=False)
    empty = await invoke("embed_mask_sweep", **options, time_budget_sec=0.001)
    assert empty == {"items": [], "completed_count": 0, "remaining_indices": list(range(32)), "partial": True,
                     "formatted_text": text, "dimension": MODELS[model]["dimension"]}
    await invoke("embed_mask_sweep", **options, time_budget_sec=0, error="time_budget_sec")
    await invoke("embed_mask_sweep", **options, return_token_states_span=[0, 1], error="return_vectors")
    # Time enough for several warm conditions, too little for all 32.
    before = time.monotonic()
    await invoke("embed_mask_sweep", model=model, input=text, masks=masks[:4], return_vectors=False)
    budget = max(0.1, time.monotonic() - before)
    before = time.monotonic()
    partial_result = await invoke("embed_mask_sweep", **options, time_budget_sec=budget)
    elapsed = time.monotonic() - before
    done = partial_result["completed_count"]
    assert 0 < done < 32 and partial_result["partial"] and done == len(partial_result["items"])
    assert partial_result["remaining_indices"] == list(range(done, 32))
    assert [r["index"] for r in partial_result["items"]] == list(range(done))
    before = time.monotonic()
    job = await invoke("start_mask_sweep_job", **{**options, "masks": masks})
    assert job["total"] == 96 and job["state"] == "queued"
    await invoke("start_mask_sweep_job", **options, error="queue_full")
    job_id = job["job_id"]

    async def status():
        return await invoke("get_mask_sweep_job", job_id=job_id, limit=1)

    active = await status()
    assert active["state"] == "running" and (await invoke("runtime_status"))["sweep_jobs"]["running"]
    # An interactive request can finish while the job is still running.
    await invoke("inspect_input", model=model, input=text)
    assert (await status())["state"] == "running"
    final = await until(status, lambda j: j["state"] not in ("running", "queued"), timeout=300)
    assert final["state"] == "completed" and final["completed_count"] == 96 and not final["partial"], final
    seconds = time.monotonic() - before
    rows = []
    while True:
        page = await invoke("get_mask_sweep_job", job_id=job_id, offset=len(rows), limit=32)
        rows.extend(page["items"])
        if page["next_offset"] is None:
            break
        assert page["next_offset"] == len(rows)
    assert len(rows) == 96 and all("error" not in r for r in rows)
    assert rows[:done] == partial_result["items"]
    assert [r["index"] for r in rows] == list(range(96)) and len({r["mask_id"] for r in rows}) == 96
    await until(lambda: invoke("runtime_status"), lambda r: r["sweep_jobs"]["retained"] == 0, timeout=8)
    await invoke("get_mask_sweep_job", job_id=job_id, error="job_not_found")
    return {"input": text, "partial_budget_sec": budget, "partial_elapsed_sec": elapsed, "completed_count": done,
            "remaining_indices": partial_result["remaining_indices"], "zero_completed": True, "job_seconds": seconds,
            "job_completed": len(rows), "ttl_expired": True, "concurrency_limited": True, "sync_priority": True}


async def check_mechanisms(session, call, until):
    invoke = partial(call, session)
    tools = {tool.name: tool for tool in (await session.list_tools()).tools}
    sync = tools["embed_mask_sweep"].inputSchema["properties"]
    start = tools["start_mask_sweep_job"].inputSchema["properties"]
    assert sync.keys() == start.keys() and sync["masks"]["not"]["minItems"] == 33 and start["masks"]["not"]["minItems"] == 129
    assert not tools["start_mask_sweep_job"].annotations.readOnlyHint and tools["get_mask_sweep_job"].annotations.readOnlyHint
    status = await invoke("runtime_status")
    assert status["sync_timeout_sec"] == 211 and status["sweep_jobs"]["ttl_sec"] == 3
    evidence = {"sync_timeout_sec": status["sync_timeout_sec"], "sweep_ttl_sec": 3, "models": {}}
    for model in MODELS:
        result = evidence["models"][model] = {}
        result["bias"] = await check_bias(invoke, model)
        result["spans"] = await check_offsets(invoke, model)
        result["trajectory"] = await check_trajectory(invoke, model)
        result["summary"] = await check_summary(invoke, model)
        print(f"{model}: scoped bias, span mass, offsets, probes, pooling and similarities passed", flush=True)
    evidence["rope"] = await check_rope(invoke)
    evidence["sweeps"] = await check_sweep_jobs(invoke, until)
    return evidence
