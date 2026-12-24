"""End-to-end acceptance cases for the packed EmbeddingGemma 2 text path."""
import base64
import json
import math
import random
import struct
import time
from functools import partial
from itertools import pairwise

from contracts import FULL_ATTENTION_LAYERS, digest
from jsonschema import Draft202012Validator
from sequence_sets import MODEL, Plan, SequenceSet

ALL = list(range(24))
CARS = ["toyota", "honda", "ford", "bmw"]
ANIMALS = ["tiger", "wolf", "puma", "lynx"]
TARGET = ["data", "red", "jaguar.txt"]
PROBE = {"sequence": 0, "component": 2, "char_span": [0, 6], "layers_0based": ALL}
POOLS = ["unit_sequence_mean", "token_mean"]


def paths(red=CARS, blue=ANIMALS):
    rows = [TARGET]
    rows.extend(["data", parent, name + ".txt"] for parent, names in (("red", red), ("blue", blue)) for name in names)
    rows.extend(["data", f"p{i % 10}", f"f{i:03}.txt"] for i in range(91))
    return rows


def vector(row):
    value = row.get("embedding", row.get("vector"))
    if isinstance(value, str):
        value = struct.unpack(f"<{row['dimension']}f", base64.b64decode(value, validate=True))
    assert len(value) == row["dimension"] and all(map(math.isfinite, value))
    return value


def unit_mean(rows):
    mean = [math.fsum(col) / len(rows) for col in zip(*rows, strict=True)]
    norm = math.hypot(*mean)
    return [x / norm for x in mean]


def sequence_map(r):
    return dict(zip(r["sequence_ids"], r["sequence_vectors"], strict=True))


def check_mapping(inputs, result):
    assert result["input_count"] == len(inputs)
    assert result["sequence_count"] == len(set(map(tuple, inputs)))
    assert [result["sequence_ids"][i] for i in result["input_to_sequence"]] == [digest(row) for row in inputs]
    assert result["attention"]["rule_count"] == 0


async def limits(session, run, schemas):
    inputs = [f"/data/{i % 12:02}/f{i:03}.txt" for i in range(100)]
    tests = {}
    rule = {"action": "allow", "query": {"match_text": "東京"}, "key": {"match_text": "桜"}}
    other = {"action": "block", "query": {"kind": "all"}, "key": {"match_text": "桜"}}
    source = "東京の桜は春に満開になる。"

    async def rejected(tool, label, n, maximum, **args):
        params = {"model": MODEL, **args}
        assert not Draft202012Validator(schemas[tool]).is_valid(params)
        response = await session.call_tool(tool, params)
        assert response.isError
        info = response.structuredContent["error"]
        assert (info["code"], info["count"], info["limit"]) == ("limit_exceeded", n, maximum)
        tests[label] = info

    for n in (17, 100):
        await rejected("embed_set", f"members_{n}", n, 16, inputs=inputs[:n])
    for n in (65, 198):
        await rejected("embed", f"rules_{n}", n, 64, input=source, mask={"rules": [rule] * (n - 1) + [other]})
    await rejected("embed_set", "chunked_257", 257, 256, allow_chunking=True, inputs=["a"] * 257)
    assert "count_warnings" in await run("embed_set", inputs=["x"] * 16)
    assert "count_warnings" in await run("embed", input=source, mask={"rules": [rule] * 64})
    await run("embed_set", inputs=inputs[:16], expected_input_count=100, error="count_mismatch")
    await run("embed", input=source, mask={"rules": [rule] * 64, "expected_rule_count": 198}, error="count_mismatch")
    await run("embed_sequence_set", sequences=[["a"]], expected_sequence_count=2, error="count_mismatch")
    vectors = []
    for i in range(0, 100, 16):
        batch = await run("embed_batch", inputs=inputs[i:i + 16])
        vectors.extend(vector(row) for row in batch["items"])
    for n in (16, 17, 100):
        args = {"model": MODEL, "inputs": inputs[:n], "allow_chunking": n > 16, "expected_input_count": n}
        assert Draft202012Validator(schemas["embed_set"]).is_valid(args)
        result = await run("embed_set", **args)
        assert result["input_count"] == result["member_count"] == result["inference_count"] == n
        assert result["chunk_count"] == math.ceil(n / 16) and result["set_id"] == digest(sorted(inputs[:n]))
        delta = math.dist(vector(result), unit_mean(vectors[:n]))
        assert delta < 2e-7
        tests[f"processed_{n}"] = {"members": n, "chunks": result["chunk_count"], "l2_vs_independent": delta}
    changed = await run("embed_set", inputs=inputs[:-1] + ["changed"], allow_chunking=True)
    assert changed["set_id"] != result["set_id"] and changed["embedding"] != result["embedding"]
    repeated = await run("embed_set", inputs=inputs[1:] + inputs[:2], allow_chunking=True)
    assert repeated["input_count"] == 101 and repeated["member_count"] == 100
    assert repeated["set_id"] == result["set_id"] and repeated["embedding"] == result["embedding"]
    assert "count_warnings" not in result
    rows = [await run("embed", input=source, mask={"rules": [rule] * 63 + [last], "expected_rule_count": 64})
            for last in (rule, other)]
    assert all(r["rule_count"] == len(r["resolved_spans"]["rules"]) == 64 for r in rows)
    assert rows[0]["mask_id"] != rows[1]["mask_id"]
    tests["rule_64_l2"] = math.dist(*map(vector, rows))
    assert tests["rule_64_l2"] > 0
    return tests


async def layout_checks(run):
    rows = [["data", "赤", "<bos>犬😺<eos>"], TARGET, ["blue", "jaguar.txt"], TARGET]
    args = {"sequences": rows, "attention": {"scope": "same_parent", "open_layers_0based": [5, 11]},
            "probes": [{**PROBE, "sequence": 3}]}
    layout = await run("inspect_sequence_set", **args)
    check_mapping(rows, layout)
    assert layout["inference_count"] == 0
    assert layout["token_count"] == len(layout["tokens"]) == len(layout["position_ids"]) == len(layout["token_ids"])
    for unit, (start, end) in zip(layout["units"], layout["unit_spans"], strict=True):
        assert (unit["bos"], unit["eos"]) == (start, end - 1)
        assert layout["position_ids"][start:end] == list(range(end - start))
        ids = layout["token_ids"][start:end]
        assert ids.count(ids[0]) == ids.count(ids[-1]) == 1 and ids[0] != ids[-1]
        assert all(start < a < b < end for a, b in unit["component_spans"])
    a, b = layout["probes"][0]["span"]
    assert "".join(layout["tokens"][a:b]) == "jaguar"
    assert layout["probes"][0]["sequence_index"] == layout["input_to_sequence"][1]
    out = await run("embed_sequence_set", **args, encoding="float")
    assert out["layout_id"] == layout["layout_id"] and out["inference_count"] == 1
    probe = out["probes"][0]
    assert len(probe["projected"]["embedding"]) == 768 and [b["layer"] for b in probe["block_outputs"]] == ALL
    assert all(len(row["vector"]) == 512 for row in probe["block_outputs"])
    for change in ({"serialization": "words"}, {"attention": {"scope": "all"}}, {"canonicalize": False}):
        variant = await run("inspect_sequence_set", **{**args, **change})
        assert variant["layout_id"] != layout["layout_id"]
    for invalid in ([], [[]], [[".."]], [[""]], [["a/b"]]):
        await run("inspect_sequence_set", sequences=invalid, error="input" if invalid and invalid[0] and invalid[0][0] else "sequences")
    await run("embed_sequence_set", sequences=[TARGET], probes=[{**PROBE, "sequence": 3}], error="invalid_input")
    await run("embed_sequence_set", sequences=[["a " * 2200]], error="limit_exceeded")
    return {"tokens": layout["token_count"], "deduplicated_sequences": layout["sequence_count"],
            "literal_controls_isolated": True, "original_probe_span": [a, b]}


async def boundary_checks(session, run):
    rows = [[f"q{i:03}!"] for i in range(256)]
    start = time.monotonic()
    result = await run("embed_sequence_set", sequences=rows, expected_sequence_count=256)
    duration = time.monotonic() - start
    assert result["token_count"] == result["max_tokens"] == 2048
    assert result["sequence_count"] == 256 and result["inference_count"] == 1
    assert "sequence_vectors" not in result and "probes" not in result
    # Force exactly one additional digit (punctuation may merge).
    rows[-1] = ["q2550!"]
    failures = []
    for tool in ("inspect_sequence_set", "embed_sequence_set"):
        response = await session.call_tool(tool, {"model": MODEL, "sequences": rows})
        assert response.isError
        info = response.structuredContent["error"]
        assert (info["code"], info["field"], info["count"], info["limit"]) == (
            "limit_exceeded", "token_count", 2049, 2048)
        failures.append(tool)
    return {"inputs": 256, "tokens": 2048, "forward_count": 1, "duration_sec": round(duration, 3),
            "reject_2049": failures}


async def permutations(run):
    rows = paths()
    common = {"return_sequence_vectors": True, "pooling": POOLS}
    original = await run("embed_sequence_set", sequences=rows, **common)
    check_mapping(rows, original)
    assert original["inference_count"] == 1 and 512 < original["token_count"] <= 2048
    reference = sequence_map(original)
    expected = {}
    for i in range(0, len(rows), 16):
        texts = ["/" + "/".join(row) for row in rows[i:i + 16]]
        result = await run("embed_batch", inputs=texts, encoding="f32_base64")
        for path, single in zip(rows[i:i + 16], result["items"], strict=True):
            expected[digest(path)] = single
    max_l2 = max(math.dist(vector(v), vector(expected[k])) for k, v in reference.items())
    mean_error = math.dist(unit_mean([vector(x) for x in expected.values()]), vector(original["pooling"][POOLS[0]]))
    assert max_l2 < 3e-6 and mean_error < 3e-6, (max_l2, mean_error)
    weighted = [[x * v["raw_norm"] * v["token_count"] for x in vector(v)] for v in expected.values()]
    token_error = math.dist(unit_mean(weighted), vector(original["pooling"][POOLS[1]]))
    assert token_error < 3e-6, token_error
    single = await run("embed_sequence_set", sequences=[TARGET], **common)
    assert single["sequence_vectors"][0] == reference[digest(TARGET)]
    tests = {}
    variants = {"reverse": rows[::-1], "duplicates": rows + [rows[3], rows[1], rows[0]]}
    for seed in range(5):
        variants[f"seed_{seed}"] = random.Random(seed).sample(rows, len(rows))
    for label, inputs in variants.items():
        for canonical in (True, False):
            r = await run("embed_sequence_set", sequences=inputs, canonicalize=canonical, **common)
            check_mapping(inputs, r)
            assert r["inference_count"] == 1 and r["set_id"] == original["set_id"]
            if canonical:
                assert r["layout_id"] == original["layout_id"]
            assert sequence_map(r) == reference and r["pooling"][POOLS[0]] == original["pooling"][POOLS[0]]
            delta = math.dist(vector(r["pooling"][POOLS[1]]), vector(original["pooling"][POOLS[1]]))
            assert delta <= 1e-6, delta
            tests[f"{label}_{'sorted' if canonical else 'physical'}"] = delta
    return {"sequences": len(rows), "tokens": original["token_count"], "max_sequence_l2_vs_independent": max_l2,
            "unit_mean_l2_vs_independent": mean_error, "token_mean_l2_vs_independent": token_error,
            "target_l2_vs_solo": math.dist(vector(single["sequence_vectors"][0]), vector(expected[digest(TARGET)])),
            "all_unit_vectors_bit_equal_across_permutations": True, "token_mean_l2_permutation": tests}


async def context_checks(run):
    async def probe(rows, opened, scope="same_parent", canonical=False):
        idx = rows.index(TARGET)
        args = {"sequences": rows, "attention": {"scope": scope, "open_layers_0based": opened},
                "canonicalize": canonical, "probes": [{**PROBE, "sequence": idx}]}
        result = await run("embed_sequence_set", **args)
        check_mapping(rows, result)
        assert result["attention"]["open_layers_0based"] == opened
        assert result["attention"]["closed_layers_0based"] == sorted(set(ALL) - set(opened))
        row = result["probes"][0]
        return row["block_outputs"], row["projected"]

    sample = paths()[:9]
    other = paths(ANIMALS, CARS)[:9]
    unrelated = paths(CARS, ["rose", "lily", "tulip", "orchid"])[:9]
    isolated = await probe([TARGET], [])
    closed = await probe(sample, [])
    assert closed == isolated == await probe(sample, []) == await probe(other, [])
    cases = {}
    for name, opened in (("upper14", ALL[10:]), ("lower6", ALL[:6]), ("upper6", ALL[-6:]),
                         ("lower13", ALL[:13]), ("upper13", ALL[-13:]), ("all", ALL)):
        before, after = await probe(sample, opened), await probe(other, opened)
        assert before[0][:opened[0]] == after[0][:opened[0]] == closed[0][:opened[0]]
        assert before == await probe(unrelated, opened)
        first_difference = next((i for i, (x, y) in enumerate(zip(before[0], after[0], strict=True)) if x != y), None)
        cases[name] = {"first_open": opened[0], "first_changed_block": first_difference,
                       "target_l2_car_vs_animal": math.dist(vector(before[1]), vector(after[1])),
                       "unrelated_parent_bit_equal": True}
    large = paths()
    target = await probe(large, ALL)
    for rows in (large[::-1], large[5:] + large[:5], large[:5][::-1] + large[5:],
                 random.Random(7).sample(large, len(large)), paths(CARS, ["rose", "lily", "tulip", "orchid"])):
        assert target == await probe(rows, ALL)
    assert target == await probe(large, ALL, canonical=True)
    assert isolated == await probe(large, [])
    global_context = await probe(sample, ALL, "all")
    assert global_context == await probe(sample[::-1], ALL, "all")
    return {"open_layers": cases, "all_closed_target_equals_solo": True,
            "within_parent_group_and_offset_permutations": "bit_equal",
            "all_open_l2_vs_closed": math.dist(vector(global_context[1]), vector(closed[1]))}


async def word_checks(run):
    # Even/odd parity triples have the same marginal counts for every pair of positions.
    sets = []
    for flip in (0, 1):
        rows = [["猫" if (i >> bit) & 1 ^ flip else "犬" for bit in range(3)] for i in (0, 3, 5, 6)]
        args = {"sequences": rows, "serialization": "words", "return_sequence_vectors": True,
                "include_independent_components": True, "return_component_vectors": "all", "pooling": POOLS}
        out = await run("embed_sequence_set", **args)
        check_mapping(rows, out)
        assert out["inference_count"] == 1 and out["unit_count"] == 6 and len(out["contextual_components"]) == 12
        assert len(out["independent_vectors"]) == 2
        for i, row in enumerate(rows):
            index = out["input_to_sequence"][i]
            assert [out["independent_names"][j] for j in out["component_to_independent"][index]] == row
            regular = await run("embed", input=" ".join(row))
            assert math.dist(vector(regular), vector(out["sequence_vectors"][index])) < 3e-6
        for word, vec in zip(out["independent_names"], out["independent_vectors"], strict=True):
            regular = await run("embed", input=word)
            assert math.dist(vector(regular), vector(vec)) < 3e-6
        mixed = await run("embed_sequence_set", **args, attention={"open_layers_0based": ALL})
        assert mixed["independent_vectors"] == out["independent_vectors"]
        solo = await run("embed_sequence_set", **{**args, "include_independent_components": False})
        assert solo["pooling"] == out["pooling"]
        sets.append(out)
    assert sets[0]["independent_vectors"] == sets[1]["independent_vectors"]
    return {"triple_sets": len(sets), "independent_components": 2, "contextual_components_per_set": 12,
            "independent_match_when_open": True,
            "unit_mean_l2": math.dist(*(vector(s["pooling"][POOLS[0]]) for s in sets))}


def native_layout(client, post, rows, opened, scope="all", serialization="posix_absolute", **options):
    plan = Plan.make(SequenceSet(sequences=rows, attention={"scope": scope, "open_layers_0based": opened, **options},
                                 serialization=serialization, canonicalize=False))
    body = {"layout_namespace": "sequence-qa", "sequence_set": plan.spec, "max_tokens": 2048}
    layout = post(client, "/local/layout", {**body, "include_piece_bytes": True})
    offsets = layout["offsets"]
    body.update(layout_id=layout["layout_id"], open_layers=opened,
                regions=[{"start": start, "end": end, "layer": -1} for start, end in pairwise(offsets)])
    return body, layout


def check_edges(client, post):
    """Read actual softmax edges at virtual distance 512 and across physically distant columns."""
    rows = [["a " * 535 + "a"], ["z"]]
    body, layout = native_layout(client, post, rows, [0, 5, 11, 17, 23])
    second = layout["offsets"][1]
    assert second > 513
    expected = [(0, h, 0, second, True) for h in range(4)] + [
        (0, 0, 0, 512, True), (0, 0, 0, 513, False), (0, 0, 513, 0, False), (0, 0, 512, 0, True),
        (0, 3, second, 512, True), (0, 3, second, 513, False),
        (1, 0, 0, second, False), (1, 0, 0, 512, True),
    ] + [(layer, 1, 0, 513, True) for layer in FULL_ATTENTION_LAYERS[MODEL]]
    body["probes"] = [{"layer": layer, "head": h, "query": q, "key": k} for layer, h, q, k, _ in expected]
    result = post(client, "/local/embedding", body)
    for observed, (_, _, _, _, visible) in zip(result["probes"], expected, strict=True):
        assert observed["allowed"] == visible and 0 <= observed["probability"] <= 1, observed
        assert visible or observed["probability"] == 0
    return {"token_count": layout["token_count"], "second_bos_physical": second, "edges": result["probes"]}


def check_dense(client, post):
    """Manual rectangular masks on native text vs packed layout, controlling ARM row alignment."""
    cases = {
        "base": [["data", "red", "jan", "engine.txt"], ["data", "blue", "feb", "tiger.txt"]],
        "swap_leaf": [["data", "red", "jan", "tiger.txt"], ["data", "blue", "feb", "engine.txt"]],
        "swap_directories": [["data", "jan", "red", "engine.txt"], ["data", "feb", "blue", "tiger.txt"]],
        "same_name": [["data", "red", "jan", "tiger.txt"], ["data", "blue", "feb", "tiger.txt"]],
        "same_parent": [["data", "red", "jan", "engine.txt"], ["data", "red", "jan", "tiger.txt"]],
        "words": [["dog", "chases", "cat"], ["cat", "chases", "dog"]],
    }
    record = {}
    for name, rows in cases.items():
        rows = sorted(rows)
        variants = [("all", ALL)]
        if name == "same_parent":
            variants += [("all", []), ("same_parent", ALL[:6]), ("same_parent", ALL[-6:]),
                         ("all", ALL[:13]), ("all", ALL[-13:]), ("same_parent", ALL[10:])]
        if name == "base":
            variants += [("same_parent", ALL), ("shared_prefix", ALL)]
        for scope, opened in variants:
            words = name == "words"
            extra = {"prefix_length": 1} if scope == "shared_prefix" else {}
            packed, layout = native_layout(client, post, rows, opened, scope, "words" if words else "posix_absolute", **extra)
            n, cut = layout["token_count"], layout["offsets"][1]
            # Literal boundaries here only exercise the old single-text path as an independent reference.
            text = "<eos><bos>".join((" ".join(row) if words else "/" + "/".join(row)) for row in rows)
            manual = {"parts": [{"type": "text", "text": text}], "layout_namespace": "dense-qa", "max_tokens": 2048}
            old = post(client, "/local/layout", {**manual, "include_tokens": True})
            assert old["token_ids"] == layout["token_ids"], (name, old["tokens"])
            closed = sorted(set(ALL) - set(opened)) if scope != "same_parent" or rows[0][:-1] == rows[1][:-1] else ALL
            left, right = {"kind": "range", "start": 0, "end": cut}, {"kind": "range", "start": cut, "end": n}
            rules = [{"action": "block", "layers": closed, "heads": "all", "query": q, "key": k}
                     for q, k in [(left, right), (right, left)]] if closed else []
            probes = [{"layer": layer, "head": 0, "query": 0, "key": cut} for layer in [0, 5, 9, 10, 11, 12, 17, 23]]
            # The raw rectangular path has a single contiguous GEMM. Eliminate
            # tail-kernel differences for unaligned synthetic strings in both paths.
            pad = bool(cut % 4 or (n - cut) % 4)
            manual.update(rules=rules, position_ids=[*range(cut), *range(n-cut)], layout_id=old["layout_id"],
                          layer_probe_layers=ALL, return_layer_vectors=True, probes=probes, pad_gemm_rows=pad,
                          pool_span={"start": 0, "end": cut})
            packed.update(probes=probes, pad_gemm_rows=pad,
                          regions=[{"start": 0, "end": cut, "layer": layer} for layer in [-1, *ALL]])
            a = post(client, "/local/embedding", packed)
            b = post(client, "/local/embedding", manual)
            projection = unit_mean([vector(a["layer_probes"][0])])
            delta = math.dist(projection, b["embedding"])
            max_block = max(math.dist(vector(x), vector(y)) for x, y in
                            zip(a["layer_probes"][1:], b["layer_probes"], strict=True))
            prob_delta = max(abs(p["probability"] - q["probability"]) for p, q in
                             zip(a["probes"], b["probes"], strict=True))
            assert all(p["allowed"] == q["allowed"] == (p["layer"] not in closed)
                       for p, q in zip(a["probes"], b["probes"], strict=True))
            assert delta < 3e-6 and max_block < 1e-5 and prob_delta < 1e-6, (name, cut, n, scope, opened, delta, max_block)
            key = f"{name}_{scope}_{opened[0] if opened else 'closed'}_{len(opened)}"
            record[key] = {"tokens": [cut, n-cut], "pad_gemm_rows": pad, "projection_l2": delta,
                           "max_block_l2": max_block, "max_attention_abs": prob_delta}
    return record


async def check_sequences(session, call):
    schemas = {t.name: t.inputSchema for t in (await session.list_tools()).tools}
    assert len(schemas) == 23
    for name in ("embed_set", "inspect_sequence_set", "embed_sequence_set", "submit_embedding_job", "embed"):
        schema = schemas[name]
        assert '"maxItems"' not in json.dumps(schema)
        Draft202012Validator.check_schema(schema)
    for model in (await call(session, "list_models"))["models"]:
        features = model["text_experiments"]
        assert features["max_rules"] == 64 and features["embed_set"]["max_chunked_inputs"] == 256
        assert bool(features["sequence_sets"]) == (model["id"] == MODEL)
    run = partial(call, session, model=MODEL)
    evidence = {"limits": await limits(session, run, schemas), "token_limit": await boundary_checks(session, run)}
    for check in (layout_checks, word_checks, permutations, context_checks):
        evidence[check.__name__] = await check(run)
        print(f"Sequence sets passed {check.__name__}", flush=True)
    return evidence


async def start_sequence_job(session, call, until):
    sample = {"sequences": paths()[:9], "attention": {"scope": "same_parent", "open_layers_0based": ALL[10:]},
              "probes": [{**PROBE, "layers_0based": [0, 5, 12, 23]}], "return_component_vectors": "last",
              "return_sequence_vectors": True, "include_independent_components": True}
    expected = await call(session, "embed_sequence_set", model=MODEL, encoding="float", **sample)
    args = {"model": MODEL, "encoding": "float", "idempotency_key": "qa-packed-restart",
            "inputs": [sample, {"sequences": [["x " * 2150]]}, {"sequences": [[".."]]}, *([sample] * 6)]}
    job = await call(session, "submit_embedding_job", **args)
    status = await until(lambda: call(session, "embedding_job_status", job_id=job["job_id"]),
                         lambda r: 1 <= r["done"] < r["total"])
    page = await call(session, "embedding_job_results", job_id=job["job_id"], limit=1)
    assert page["items"][0] == {"index": 0, **expected}
    return args, job["job_id"], page["items"][0], status["done"]


async def resume_sequence_job(session, call, until, receipt):
    args, job_id, first, done = receipt
    replay = await call(session, "submit_embedding_job", **args)
    assert replay["job_id"] == job_id and replay["replayed"] and replay["done"] >= done
    await call(session, "submit_embedding_job", **{**args, "inputs": args["inputs"][:1]}, error="idempotency_conflict")
    status = await until(lambda: call(session, "embedding_job_status", job_id=job_id),
                         lambda r: r["state"] in ("completed", "failed"), timeout=120)
    assert status["state"] == "completed" and status["done"] == len(args["inputs"])
    cursor, rows, pages = None, [], 0
    while True:
        page = await call(session, "embedding_job_results", job_id=job_id, cursor=cursor, limit=2)
        rows.extend(page["items"])
        cursor = page["next_cursor"]
        pages += 1
        if not cursor:
            break
    assert rows[0] == first and [row["index"] for row in rows] == list(range(len(rows)))
    assert rows[1]["error"]["code"] == "limit_exceeded" and rows[1]["error"]["count"] > 2048
    assert rows[1]["error"]["limit"] == 2048 and rows[2]["error"]["code"] == "invalid_input"
    assert all(row == {**first, "index": i} for i, row in enumerate(rows[3:], start=3))
    return {"checkpoint_done": done, "items": len(rows), "pages": pages, "replayed": True,
            "over_limit": rows[1]["error"], "invalid_component": rows[2]["error"]["code"]}
