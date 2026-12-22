"""Head intervention and numerical isolation regressions, via a real MCP connection."""
import base64
from functools import partial
from hashlib import sha256
import json
import math
from pathlib import Path
import time

from contracts import MODELS, canonical
from experiment_checks import delta, real_embedding, unpack
from mechanism_checks import named, pair, similarity


GEMMA = "embeddinggemma2"
TARGET = "東京の桜は春に満開になる。"
ALL = {"kind": "all"}
FULL = [5, 11, 17, 23]


def scale(layer, head, value):
    return {"layers": [layer], "heads": [head], "scale": value}


async def check_model(invoke, model):
    spec = MODELS[model]
    text = TARGET if model == GEMMA else "A river bank near a hill."
    layout = await invoke("inspect_input", model=model, input=text, include_tokens=True)
    n, last = layout["token_count"], spec["layers"] - 1
    pairs = [pair("all", [0, n], [0, n]), pair("first", [0, n], [0, 1])]
    scope = {"layers": [last], "heads": [1]}
    block = {**scope, "action": "block", "query": ALL, "key": ALL}
    masks = [named("native", {}), named("zero", {"head_scales": [scale(last, 1, 0)]}),
             named("empty", {"rules": [block], "allow_empty_row": True}),
             named("one", {"head_scales": [scale(last, 1, 1)]}),
             named("double", {"head_scales": [scale(last, 1, 2)]}),
             named("product", {"head_scales": [scale(last, 1, 2), scale(last, 1, 0.5)]}),
             named("strict", {"rules": [block]}),
             named("one_empty", {"layout_id": layout["layout_id"], "rules": [{**block, "query": [0, 1]}],
                                 "allow_empty_row": True})]
    if model == GEMMA:
        masks.append(named("bos_only", {"rules": [{**block, "key": {"special": "bos", "invert": True}}]}))
    args = dict(input=text, model=model, span_pairs=pairs)
    rows = (await invoke("embed_mask_sweep", **args, masks=masks, encoding="f32_base64", attention_stats=True,
                         reference_texts=[]))["items"]
    native, zero, empty, one, double, product, strict, one_empty = rows[:8]
    assert strict["error"]["code"] == "invalid_input", strict.get("error")
    selected = last * spec["heads"] + 1
    for r in rows:
        if r is strict:
            continue
        v = real_embedding(r, model)
        assert abs(r["cos_vs_native"] - similarity(v, real_embedding(native, model))) < 1e-12
        if r is not empty and r is not one_empty:
            assert all(h["span_mass"]["all"] == 1 for h in r["attention_stats"])
    for a, b in ((native, one), (native, product), (zero, empty)):
        assert a["embedding"] == b["embedding"] and a["raw_norm"] == b["raw_norm"], (model, a["name"], b["name"])
    assert len({r["embedding"] for r in (native, zero, double)}) == 3, model
    assert native["attention_stats"] == zero["attention_stats"] == double["attention_stats"]
    assert all(a == b for i, (a, b) in enumerate(zip(empty["attention_stats"], native["attention_stats"], strict=True))
               if i != selected)
    assert empty["attention_stats"][selected]["span_mass"] == {"all": 0, "first": 0}
    assert empty["attention_stats"][selected]["mean_entropy"] == 0
    assert abs(one_empty["attention_stats"][selected]["span_mass"]["all"] - (n-1)/n) < 1e-7
    if model == GEMMA:
        bos = rows[-1]
        assert bos["attention_stats"][selected]["span_mass"]["first"] == 1
        assert bos["embedding"] != zero["embedding"]
    # Check the default and explicit head mode, nested stats and batch overrides.
    plain = await invoke("embed", **args, encoding="f32_base64")
    head = await invoke("embed", **args, encoding="f32_base64", span_pairs_granularity="head")
    assert plain == head
    reduced = (await invoke("embed_batch", model=model, encoding="f32_base64",
                            inputs=[text, {"input": text, "span_pairs_granularity": "summary"}],
                            span_pairs=pairs, attention_stats=True,
                            span_pairs_granularity="layer"))["items"]
    for r in reduced:
        assert r["embedding"] == head["embedding"]
    heads = head["attention_stats"]
    layers, summary = (r["attention_stats"] for r in reduced)
    assert len(layers) == spec["layers"] and len(heads) == spec["layers"] * spec["heads"]
    assert set(summary) == ({"mean_all", "mean_full", "mean_sliding"} if model == GEMMA else {"mean_all"})
    for i, row in enumerate(layers):
        assert set(row) == {"layer", "span_mass"} and row["layer"] == i
        for key in ("all", "first"):
            group = [h["span_mass"][key] for h in heads if h["layer"] == i]
            assert math.isclose(row["span_mass"][key], sum(group)/len(group), rel_tol=1e-12)
    for group, masses in summary.items():
        for key in ("all", "first"):
            expected = [h["span_mass"][key] for h in heads if group == "mean_all" or
                        ((h["layer"] in FULL) == (group == "mean_full"))]
            assert math.isclose(masses[key], sum(expected)/len(expected), rel_tol=1e-12)
    if model != GEMMA:
        await invoke("embed", **args, pad_gemm_rows=True, error="invalid_input")
    controls = {}
    for special, key in (("bos", [0, 1]), ("eos", [n-1, n])):
        present = native["attention_stats"][0]["mean_" + special] is not None
        controls[special] = present
        edit = {**scope, "bias": -2, "query": ALL}
        by_name = {"rules": [{**edit, "key": {"special": special}}]}
        if present:
            auto = await invoke("embed", **args, mask=by_name)
            explicit = await invoke("embed", **args, mask={"layout_id": layout["layout_id"],
                                                          "rules": [{**edit, "key": key}]})
            assert auto == explicit, (model, special)
        else:
            await invoke("embed", **args, mask=by_name, error="invalid_input")
    details = {r["name"]: {k: r[k] for k in ("raw_norm", "cos_vs_native")}
               for r in rows if r["name"] in ("native", "zero", "empty", "double", "bos_only")}
    print(model, f"L{last}H1", details, flush=True)
    return {"input": text, "token_count": n, "layer": last, "query_head": 1, "metrics": details,
            "boundary_tokens": controls,
            "one_and_product_equal_native": True, "empty_equals_zero": True, "summary": summary}


async def check_selectors(invoke):
    layout = await invoke("inspect_input", model=GEMMA, input=TARGET)
    n = layout["token_count"]
    scope = {"layers": [23], "heads": [1]}
    edit = {**scope, "action": "block", "query": ALL}
    pairs = [pair("first", [0, n], [0, 1]), pair("last", [0, n], [n-1, n])]
    masks = []
    def equivalent(name, new, old):
        masks.extend([named(name, {"rules": [new]}),
                      named(name + "_ranges", {"layout_id": layout["layout_id"], "rules": old})])

    for kind, op in (("block", {"action": "block"}), ("bias", {"bias": -2.0})):
        equivalent(kind, {**scope, **op, "query": ALL, "diagonal": True},
                   [{**scope, **op, "query": [i, i+1], "key": [i, i+1]} for i in range(n)])
    equivalent("diag_intersection", {**edit, "diagonal": True, "key": {"special": "eos"}},
               [{**edit, "query": [n-1, n], "key": [n-1, n]}])
    for special, key in (("bos", [0, 1]), ("eos", [n-1, n])):
        equivalent(special, {**edit, "key": {"special": special}}, [{**edit, "key": key}])
    target = {"match_text": TARGET}
    equivalent("outside", {**edit, "query": target, "key": {**target, "invert": True}},
               [{**edit, "query": [1, n-1], "key": key} for key in ([0, 1], [n-1, n])])
    equivalent("inverted_query", {**edit, "query": {"char_span": [0, len(TARGET)], "invert": True},
                                  "key": {"special": "eos"}},
               [{**edit, "query": query, "key": [n-1, n]} for query in ([0, 1], [n-1, n])])
    rows = (await invoke("embed_mask_sweep", model=GEMMA, input=TARGET, masks=masks, span_pairs=pairs,
                         attention_stats=True, encoding="f32_base64"))["items"]
    assert len(rows) == len(masks)
    details = {}
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        real_embedding(a, GEMMA)
        real_embedding(b, GEMMA)
        assert a["embedding"] == b["embedding"] and a["attention_stats"] == b["attention_stats"], a["name"]
        details[a["name"]] = a["attention_stats"][93]["mean_self"]
    assert details["block"] == 0 and details["bias"] > 0
    assert rows[-4]["resolved_spans"]["rules"][0]["key"] == [[0, 1], [n-1, n]]
    assert rows[-2]["resolved_spans"]["rules"][0]["query"] == [[0, 1], [n-1, n]]
    await invoke("embed", model=GEMMA, input=TARGET, error="invalid_input",
                 mask={"rules": [{**edit, "key": {"kind": "range", "start": 1, "end": 3, "invert": True}}]})
    return {"equivalent_manual_masks": list(details), "self_mass": details}


async def check_heads(session, call, until):
    invoke = partial(call, session)
    tools = {t.name: t.inputSchema["properties"] for t in (await session.list_tools()).tools}
    assert len(tools) == 17
    for tool in ("embed", "embed_batch", "embed_mask_sweep", "start_mask_sweep_job"):
        assert tools[tool]["span_pairs_granularity"]["default"] == "head"
        assert tools[tool]["pad_gemm_rows"]["default"] is False
    for tool in ("embed_mask_sweep", "start_mask_sweep_job"):
        assert tools[tool]["apply_mask_to_refs"]["default"] is False
    assert tools["get_mask_sweep_job"]["limit"]["maximum"] == 128
    assert tools["get_mask_sweep_job"]["include_resolved_spans"]["default"] is True
    catalog = (await invoke("list_models"))["models"]
    assert {m["id"] for m in catalog} == MODELS.keys()
    for m in catalog:
        f = m["text_experiments"]
        assert f["span_pairs_granularity"] == ["head", "layer", "summary"]
        assert all(f[k] for k in ("head_scales", "allow_empty_row", "diagonal", "invert", "apply_mask_to_refs",
                                   "native_summary", "include_resolved_spans"))
        assert f["special"] == ["bos", "eos"] and f["threads"] == 4
        assert f["max_async_sweep"] == f["max_compact_page"] == f["max_head_scales"] == 128
        assert f["max_page"] == f["max_sweep"] == 32
        assert f["pad_gemm_rows"] == (m["id"] == GEMMA)
        assert f.get("full_attention_layers") == (FULL if m["id"] == GEMMA else None)
    result = {"models": {m: await check_model(invoke, m) for m in MODELS}}
    result["selectors"] = await check_selectors(invoke)
    print("Selectors matched explicit ranges", flush=True)
    result["isolation"] = await check_isolation(session, call, 4)
    result["bytes"] = await check_payloads(session)
    result["references"] = await check_symmetric(invoke, until)
    result["compact"] = await check_compact(invoke, until)
    result["long"] = await check_long(invoke)
    return result


async def check_isolation(session, call, threads):
    invoke = partial(call, session)
    assert (await invoke("runtime_status"))["threads"] == threads
    target = {"match_text": TARGET}
    mask = {"rules": [{"action": "block", "query": target, "key": {**target, "invert": True}}]}
    samples = [(TARGET, 12, 1), ("猫。" + TARGET, 14, 3), (" red" * 13 + TARGET, 25, 14),
               (TARGET + "猫。", 14, 1), (" red" * 2 + TARGET + " red" * 11, 25, 3)]
    pairs = [pair("inside", target, target)]
    report = {}
    for padded in (False, True):
        rows = (await invoke("embed_batch", model=GEMMA, encoding="f32_base64", pad_gemm_rows=padded,
                             inputs=[{"input": text, "mask": mask} for text, _, _ in samples],
                             pool_span=target, reset_span_positions=target, return_token_states_span=target,
                             span_pairs=pairs, span_pairs_granularity="summary",
                             layer_probe_layers=list(range(24)), return_layer_vectors=True))["items"]
        base = rows[0]
        x = real_embedding(base, GEMMA)
        group = report["padded" if padded else "default"] = []
        for r, (text, n, start) in zip(rows, samples, strict=True):
            y = real_embedding(r, GEMMA)
            assert r["token_count"] == n and r["resolved_spans"]["pool_span"] == [start, start+10]
            assert r["position_ids"][start:start+10] == list(range(10))
            assert r.get("pad_gemm_rows", False) == padded
            assert all(abs(m["inside"] - 1) < 1e-6 for m in r["attention_stats"].values())
            assert r["token_states"]["dimension"] == 512 and len(y) == 768
            diffs = [abs(a["raw_norm"] - b["raw_norm"]) for a, b in
                     zip(base["layer_probes"], r["layer_probes"], strict=True)]
            group.append({"input": text, "n": n, "start": start, "raw_norm": r["raw_norm"],
                          "cos": similarity(x, y), "max_abs": delta(x, y),
                          "states_max_abs": delta(unpack(base), unpack(r)), "layer_norm_diffs": diffs,
                          "sha256_f32": sha256(base64.b64decode(r["embedding"])).hexdigest()})
            if padded or (n, start) != (14, 3):
                assert base["embedding"] == r["embedding"] and base["token_states"]["data"] == r["token_states"]["data"]
                assert base["layer_probes"] == r["layer_probes"]
            else:
                assert max(diffs[:8]) < 1e-6 and 6e-4 < diffs[8] < 8e-4 and 0.99 < similarity(x, y) < 0.999
    assert report["padded"][0] == report["default"][0]
    print(f"Isolation reproduces at {threads} threads. Padding restores identical vectors, states and probes.", flush=True)
    return report


async def check_payloads(session):
    # Same input, probes and interventions in all modes. Measure both transport representations.
    masks = [named(f"L{i//4}H{i%4}", {"head_scales": [scale(i//4, i%4, 0)]}) for i in range(21)]
    pairs = [pair("tokyo_to_sakura", {"match_text": "東京"}, {"match_text": "桜"}),
             pair("spring_to_full_bloom", {"match_text": "春"}, {"match_text": "満開"})]
    args = dict(model=GEMMA, input=TARGET, masks=masks, return_vectors=False, span_pairs=pairs)
    sizes = {}
    for mode in ("head", "layer", "summary"):
        response = await session.call_tool("embed_mask_sweep", {**args, "span_pairs_granularity": mode})
        obj = response.structuredContent
        assert not response.isError and len(obj["items"]) == 21
        metrics = [(r["raw_norm"], r["cos_vs_native"]) for r in obj["items"]]
        if mode == "head":
            reference = metrics
            originals = obj["items"]
        else:
            assert metrics == reference
        for i, row in enumerate(obj["items"]):
            stats = row["attention_stats"]
            assert "embedding" not in row
            assert len(stats) == {"head": 96, "layer": 24, "summary": 3}[mode]
            if mode == "summary":
                for p in pairs:
                    key = p["name"]
                    expected = math.fsum(h["span_mass"][key] for h in originals[i]["attention_stats"])/96
                    assert stats["mean_all"][key] == expected
        sizes[mode] = {"structured_json_bytes": len(canonical(obj).encode()),
                       "text_bytes": sum(len(c.text.encode()) for c in response.content),
                       "mcp_result_bytes": len(response.model_dump_json(by_alias=True, exclude_none=True).encode())}
        assert json.loads(response.content[0].text) == obj
        if mode != "head":
            assert sizes[mode]["text_bytes"] == sizes[mode]["structured_json_bytes"]
    for key, size in sizes["summary"].items():
        assert size < sizes["head"][key] / 8 and size < sizes["layer"][key]
    print("21 masks × 2 pairs:", sizes, flush=True)
    return {"masks": len(masks), "pairs": pairs, "input": TARGET, "return_vectors": False, "bytes": sizes}


async def wait_for_job(invoke, until, job_id):
    return await until(lambda: invoke("get_mask_sweep_job", job_id=job_id, limit=1),
                       lambda page: page["state"] not in ("queued", "running"), timeout=360)


async def check_symmetric(invoke, until):
    refs = ["川のバンク沿いを歩く。", "今年は満開の桜を見た。"]
    masks = [named(p, {"preset": p}) for p in ("native", "causal", "drop_bos", "self_only")]
    masks.append(named("scaled", {"head_scales": [scale(23, 1, 0)]}))
    args = dict(model=GEMMA, input=TARGET, reference_texts=refs, pooling_override="last")
    for tool in ("embed_mask_sweep", "start_mask_sweep_job"):
        await invoke(tool, **args, apply_mask_to_refs=True, error="invalid_input",
                     masks=[named("rule", {"rules": [{"action": "block", "query": ALL, "key": {"match_text": "桜"}}]})])
    plain = (await invoke("embed_mask_sweep", **args, masks=masks))["items"]
    symmetric = (await invoke("embed_mask_sweep", **args, masks=masks, apply_mask_to_refs=True))["items"]
    receipt = await invoke("start_mask_sweep_job", **args, masks=masks, apply_mask_to_refs=True, return_vectors=False)
    await wait_for_job(invoke, until, receipt["job_id"])
    job = await invoke("get_mask_sweep_job", job_id=receipt["job_id"])
    assert job["state"] == "completed" and job["native_summary"]["cos_vs_refs"] == plain[0]["cos_vs_refs"]
    assert job["native_summary"]["layer_probes"] == []
    errors = []
    for m, a, b, c in zip(masks, plain, symmetric, job["items"], strict=True):
        assert a["embedding"] == b["embedding"] and a["cos_vs_native"] == b["cos_vs_native"]
        assert b["cos_vs_refs"] == c["cos_vs_refs"]
        ref_items = [{"input": text, "mask": m["mask"]} for text in refs]
        vectors = (await invoke("embed_batch", inputs=ref_items, model=GEMMA, pooling_override="last"))["items"]
        for score, r in zip(b["cos_vs_refs"], vectors, strict=True):
            errors.append(abs(score - similarity(real_embedding(b, GEMMA), real_embedding(r, GEMMA))))
    assert max(errors) < 1e-12 and symmetric[3]["cos_vs_refs"] != plain[3]["cos_vs_refs"]
    return {"references": refs, "conditions": [m["name"] for m in masks], "max_cosine_error": max(errors),
            "self_only_native_refs": plain[3]["cos_vs_refs"], "self_only_symmetric": symmetric[3]["cos_vs_refs"]}


async def check_compact(invoke, until):
    names = [named(f"L{i//4}H{i%4}", {"head_scales": [scale(i//4, i%4, 0)]}) for i in range(96)]
    masks = names + [named(f"extra{i}", {"head_scales": [scale(i//4, i%4, 2)]}) for i in range(32)]
    args = dict(model=GEMMA, input=TARGET, reference_texts=["春の東京"], pool_span={"match_text": "桜"},
                return_vectors=False, layer_probe_layers=[5, 23], span_pairs_granularity="summary",
                span_pairs=[pair("tokyo", {"match_text": "桜"}, {"match_text": "東京"})])
    expected = (await invoke("embed_mask_sweep", **args, masks=[named("native", {}), names[0]]))["items"]
    before = time.monotonic()
    receipt = await invoke("start_mask_sweep_job", **args, masks=masks)
    job_id = receipt["job_id"]
    assert receipt["total"] == 128 and receipt["native_summary"] is None
    await invoke("get_mask_sweep_job", job_id=job_id, limit=128, error="invalid_input")
    completed = await wait_for_job(invoke, until, job_id)
    assert completed["state"] == "completed", completed.get("error")
    elapsed = time.monotonic() - before
    page = await invoke("get_mask_sweep_job", job_id=job_id, limit=128, include_resolved_spans=False)
    assert page["next_offset"] is None and page["completed_count"] == len(page["items"]) == 128
    assert not page["partial"] and not page["remaining_indices"]
    assert page["native_summary"] == {k: expected[0][k] for k in ("raw_norm", "cos_vs_refs", "layer_probes")}
    assert len({r["mask_id"] for r in page["items"]}) == 128
    for i, r in enumerate(page["items"]):
        assert r["index"] == i and r["name"] == masks[i]["name"]
        assert "error" not in r and "embedding" not in r and "resolved_spans" not in r
        assert set(r["attention_stats"]) == {"mean_all", "mean_full", "mean_sliding"}
    replay = await invoke("get_mask_sweep_job", job_id=job_id, limit=32)
    assert replay["next_offset"] == 32 and replay["items"][0] == {**expected[1], "index": 0}
    vector_job = await invoke("start_mask_sweep_job", model=GEMMA, input=TARGET, masks=names[:1])
    await invoke("get_mask_sweep_job", job_id=vector_job["job_id"], include_resolved_spans=False,
                 limit=33, error="invalid_input")
    vector_page = await wait_for_job(invoke, until, vector_job["job_id"])
    assert "native_summary" not in vector_page and vector_page["state"] == "completed"
    return {"seconds": elapsed, "rows_one_page": len(page["items"]), "page_bytes": len(canonical(page).encode()),
            "native_summary": page["native_summary"], "default_page_replay": True}


async def check_long(invoke):
    # The first and last tokens lie outside a sliding window. Use a non-multiple of 4
    # near the model limit to exercise the extra projection rows and a scoped mask.
    evidence = []
    for n in (515, 2047):
        mask = {"head_scales": [scale(23, 1, 0)]}
        if n == 2047:
            mask["rules"] = [{"action": "block", "query": ALL, "diagonal": True,
                              "heads": [2], "layers": [23]}]
        start = time.monotonic()
        row = await invoke("embed", model=GEMMA, input=" red" * (n-2), mask=mask, pad_gemm_rows=True,
                           span_pairs=[pair("all", [0, 1], [0, n]), pair("far", [0, 1], [n-1, n])],
                           span_pairs_granularity="layer")
        elapsed = time.monotonic() - start
        real_embedding(row, GEMMA)
        assert row["token_count"] == n
        assert all(h["span_mass"]["all"] == 1 for h in row["attention_stats"])
        visible = [h["layer"] for h in row["attention_stats"] if h["span_mass"]["far"] > 0]
        assert visible == FULL, visible
        worker = (await invoke("runtime_status"))["pid"]
        peak = next(int(s.split()[1]) for s in Path(f"/proc/{worker}/status").read_text().splitlines()
                    if s.startswith("VmHWM:"))
        evidence.append({"token_count": n, "mask": mask, "seconds": elapsed, "worker_peak_rss_kib": peak,
                         "nonzero_far_layers": visible, "raw_norm": row["raw_norm"]})
    return evidence
