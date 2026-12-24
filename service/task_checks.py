"""Public JSON-RPC tests with independent hand-written prompts and float32 references."""
import base64
from functools import partial
import json
import math
import struct
import time

from contracts import MODELS, canonical
from experiment_checks import delta


GEMMA = "embeddinggemma2"
DIMS = [768, 512, 256, 128]
BODY = "東京の桜は春に満開になる。"
DOC = {"text": BODY, "title": "東京の桜", "task": "document"}
BLOCK = {"rules": [{"action": "block", "query": "body", "key": "prefix"}]}
MASS = {"span_pairs": [{"name": "body_to_title", "query_span": "body", "key_span": "title"}],
        "span_pairs_granularity": "summary"}
# Independent expected strings, including exact delimiters and spaces.
HEADERS = {
    "none": "", "search_query": "task: search result | query: ",
    "question_answering": "task: question answering | query: ",
    "fact_checking": "task: fact checking | query: ", "code_retrieval": "task: code retrieval | query: ",
    "document": "title: none | text: ", "classification": "task: classification | query: ",
    "clustering": "task: clustering | query: ", "sentence_similarity": "task: sentence similarity | query: ",
}
QUERIES = [{"task": "search_query", "text": "東京の桜はいつ咲く？"},
           {"task": "question_answering", "text": "銀行に何を預ける？"}]
DOCUMENTS = [DOC, {"task": "document", "title": "銀行", "text": "普通預金口座にお金を預ける。"},
             {"task": "document", "text": "北海道では冬に雪が積もる。"}]
TEXTS = [{"task": "clustering", "text": t} for t in (
    "東京で桜を見る。", "春の上野で花見をする。", "銀行にお金を預ける。", "普通預金の利率を調べる。", "口座を開設する。")]
LABELS = ["花", "花", "金融", "金融", "金融"]


def decode(data, width):
    return struct.unpack(f"<{width}f", base64.b64decode(data, validate=True))


def length(v):
    return math.sqrt(math.fsum(x*x for x in v))


def sliced(v, width):
    v = v[:width]
    scale = length(v)
    return [x/scale for x in v]


def dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b, strict=True))


def mean(v):
    return math.fsum(v)/len(v)


async def check_formats(invoke, model, features):
    assert set(features["task_presets"]) == set(HEADERS)
    assert features["compare_texts"] and features["named_spans"] == ["prefix", "title", "body"]
    assert features["output_dim"] and features["output_dims"] and features["max_compare_items"] == 32
    inputs = [{"text": BODY, "task": task} for task in HEADERS]
    raw = [features["task_presets"][task].format(text=BODY) for task in HEADERS]
    if model == GEMMA:
        assert features["recommended_mrl_dims"] == DIMS
        assert raw == [prefix + BODY for prefix in HEADERS.values()]
        titled = "title: 東京の桜 | text: " + BODY
    elif model == "e5":
        assert not features["mrl_supported"]
        assert raw == [("" if task == "none" else "passage: " if task == "document" else "query: ") + BODY
                       for task in HEADERS]
        titled = "passage: 東京の桜\n" + BODY
    elif model == "qwen3":
        assert features["mrl_supported"]
        assert raw[1] == "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:" + BODY
        assert raw[0] == raw[5] == BODY
        titled = "東京の桜\n" + BODY
    else:
        assert not features["mrl_supported"] and raw == [BODY]*len(inputs)
        titled = "東京の桜\n" + BODY
    inputs += [DOC, {"text": BODY, "task": "document", "title": None}, {"text": BODY, "task": "document", "title": ""}]
    raw += [titled, raw[5], raw[5]]
    args = {"model": model, "encoding": "f32_base64"}
    actual = (await invoke("embed_batch", **args, inputs=inputs))["items"]
    manual = (await invoke("embed_batch", **args, inputs=raw))["items"]
    for value, direct, text in zip(actual, manual, raw, strict=True):
        assert "error" not in value and "error" not in direct, (model, text, value.get("error"), direct.get("error"))
        assert value["formatted_text"] == direct["formatted_text"] == text
        for field in ("embedding", "raw_norm", "layout_id", "token_count"):
            assert value[field] == direct[field], (model, field, text)
        spans = value["resolved_spans"]
        assert bool(spans["title"]) == (text == titled)
        assert spans["body"][1] == value["token_count"]-1
        if text == BODY:
            assert spans["prefix"] is None and spans == direct["resolved_spans"]
        else:
            assert spans["prefix"][1] == spans["body"][0]
    inspect = await invoke("inspect_input", input=DOC, model=model, include_tokens=True)
    assert inspect["formatted_text"] == titled and inspect["resolved_spans"] == actual[-3]["resolved_spans"]
    spans = inspect["resolved_spans"]
    assert spans["prefix"][0] <= spans["title"][0] < spans["title"][1] <= spans["prefix"][1]
    if model in ("e5", "minilm"):
        # These weights replace 𠮷 with <unk>. Repeated title and body must
        # still resolve by the actual token stream, never by substring search.
        unknown = {"task": "document", "text": "𠮷野家", "title": "𠮷野家"}
        check = await invoke("inspect_input", input=unknown, model=model, include_tokens=True)
        ranges = check["resolved_spans"]
        for role in ("title", "body"):
            assert check["tokens"][slice(*ranges[role])] == ["<unk>", "野", "家"]
        assert ranges["prefix"][1] == ranges["body"][0] > ranges["title"][1]
        sel = await invoke("embed", input=unknown, model=model, pool_span="body")
        direct = await invoke("embed", input=check["formatted_text"], model=model, pool_span=ranges["body"])
        assert sel["embedding"] == direct["embedding"]
    return {"bit_identical_pairs": len(actual), "titled_text": titled, "named_spans": spans, "tokens": inspect["tokens"]}


async def check_named(invoke):
    for literal in ('{"text": "example", "task": "search_query"}', '["code"]', 'null'):
        raw = await invoke("inspect_input", model=GEMMA, input=literal)
        assert raw["formatted_text"] == literal and raw["resolved_spans"]["prefix"] is None
    info = await invoke("inspect_input", model=GEMMA, input=DOC, include_tokens=True)
    spans = info["resolved_spans"]
    assert spans == {"prefix": [1, 9], "title": [3, 6], "body": [9, 19]}, info
    for k, expected in (("title", DOC["title"]), ("body", DOC["text"]), ("prefix", "title: 東京の桜 | text:")):
        a, b = spans[k]
        assert "".join(info["tokens"][a:b]).strip() == expected
    options = dict(model=GEMMA, input=DOC, pool_span="body", return_token_states_span="title",
                   reset_span_positions="body", encoding="f32_base64", **MASS)
    base = await invoke("embed", **options)
    masked = await invoke("embed", **options, mask=BLOCK)
    token_mask = {"layout_id": info["layout_id"], "rules": [{"action": "block", "query": [9, 19], "key": [1, 9]}]}
    positions = list(range(20))
    positions[9:19] = range(10)
    manual = await invoke("embed", input=info["formatted_text"], model=GEMMA, mask=token_mask,
                          position_ids=positions, pool_span=[9, 19], return_token_states_span=[3, 6],
                          span_pairs=[{"name": "body_to_title", "query_span": [9, 19], "key_span": [3, 6]}],
                          span_pairs_granularity="summary", encoding="f32_base64")
    for key in ("embedding", "mask_id", "raw_norm", "token_states", "attention_stats", "position_ids"):
        assert masked[key] == manual[key], key
    assert len(decode(masked["token_states"]["data"], 3*512)) == 3*512
    assert 0 < base["attention_stats"]["mean_all"]["body_to_title"] < 1
    assert all(v["body_to_title"] == 0 for v in masked["attention_stats"].values())
    assert masked["embedding"] != base["embedding"]
    # Item-specific overrides inside a single comparison, including removing a common mask.
    texts = [{"input": DOC, "mask": None}, {"input": DOC, "pooling_override": "mean", **MASS}]
    group = await invoke("compare_texts", model=GEMMA, texts=texts, pool_span="body", reset_span_positions="body",
                         mask=BLOCK, **MASS)
    for row, reference in zip(group["texts"], (base, masked), strict=True):
        assert row["attention_stats"] == reference["attention_stats"] and row["raw_norm"] == reference["raw_norm"]
    assert abs(group["results"][0]["similarity_matrix"][0][1] -
               dot(sliced(decode(base["embedding"], 768), 768), sliced(decode(masked["embedding"], 768), 768))) < 1e-14
    await invoke("embed", model=GEMMA, input={"text": BODY, "task": "document"}, pool_span="title", error="absent")
    await invoke("compare_texts", model=GEMMA, texts=[DOC, BODY], pool_span="prefix", error="texts[1]")
    return {"spans": spans, "unblocked": base["attention_stats"], "blocked": masked["attention_stats"],
            "manual_bits_equal": True, "reset_positions": masked["position_ids"][9:19]}


async def check_comparison(session, invoke, symmetric):
    groups = {"texts": TEXTS} if symmetric else {"queries": QUERIES, "documents": DOCUMENTS}
    flat = [item for group in groups.values() for item in group]
    manual = (await invoke("embed_batch", model=GEMMA, inputs=flat))["items"]
    args = {"model": GEMMA, **groups, "output_dims": DIMS}
    if symmetric:
        args["labels"] = LABELS
    before = time.monotonic()
    response = await session.call_tool("compare_texts", args)
    elapsed = time.monotonic() - before
    out = response.structuredContent
    assert not response.isError and out["inference_count"] == len(flat)
    content = response.content[0].text
    assert json.loads(content) == out and len(content.encode()) == len(canonical(out).encode())
    assert out["mode"] == ("symmetric" if symmetric else "asymmetric")
    assert "encoding" not in out and "embedding" not in out
    assert [r["dimension"] for r in out["results"]] == DIMS
    for row, ref in zip([r for role in groups for r in out[role]], manual, strict=True):
        for k in ("raw_norm", "token_count", "formatted_text", "resolved_spans"):
            assert row[k] == ref[k], k
        assert "embedding" not in row
    verbose = await invoke("compare_texts", **args, return_vectors=True)
    assert verbose["encoding"] == "f32_base64"
    errors, margin_errors, vector_errors, summaries = [], [], [], {}
    for row, full in zip(out["results"], verbose["results"], strict=True):
        assert "vectors" not in row
        dim = row["dimension"]
        vectors = full.pop("vectors")
        assert row == full
        expected = [sliced(r["embedding"], dim) for r in manual]
        encoded = [v for group in groups for v in vectors[group]]
        for actual, target in zip(encoded, expected, strict=True):
            v = decode(actual, dim)
            vector_errors.append(delta(v, target))
            assert abs(length(v)-1) < 1e-7
        rows = expected if symmetric else expected[:len(QUERIES)]
        columns = expected if symmetric else expected[len(QUERIES):]
        ref = [[dot(a, b) for b in columns] for a in rows]
        scores = row["similarity_matrix"]
        errors.extend(delta(a, b) for a, b in zip(ref, scores, strict=True))
        if symmetric:
            assert all(scores[i][i] == 1.0 for i in range(len(scores)))
            assert scores == [list(t) for t in zip(*scores, strict=True)]
            pos = [ref[i][j] for i in range(len(ref)) for j in range(i) if LABELS[i] == LABELS[j]]
            neg = [ref[i][j] for i in range(len(ref)) for j in range(i) if LABELS[i] != LABELS[j]]
            stats = row["cluster_stats"]
            assert (stats["within_pairs"], stats["between_pairs"]) == (len(pos), len(neg)) == (4, 6)
            errors.extend([abs(mean(pos)-stats["within_mean"]), abs(mean(neg)-stats["between_mean"]),
                           abs(mean(pos)-mean(neg)-stats["separation"])])
            summaries[dim] = stats
        else:
            for i, actual in enumerate(row["rankings"]):
                assert actual == sorted(range(len(columns)), key=lambda j: (-ref[i][j], j))
                runner_up = sorted(ref[i], reverse=True)[:2]
                margin_errors.append(abs(runner_up[0]-runner_up[1]-row["top1_margin"][i]))
            summaries[dim] = {"rankings": row["rankings"], "top1_margin": row["top1_margin"]}
    assert max(errors) < 1e-14 and max(margin_errors, default=0) < 1e-14
    assert max(vector_errors) < 3e-8
    return {"request": args, "seconds": elapsed, "mcp_text_bytes": len(content.encode()),
            "inference_count": out["inference_count"], "max_matrix_or_stats_error": max(errors),
            "max_margin_error": max(margin_errors, default=None),
            "max_f32_vector_error": max(vector_errors), "by_dimension": summaries}


async def check_dimensions(invoke, until):
    base = await invoke("embed", input=DOC, model=GEMMA)
    full = base["embedding"]
    maxima = []
    for dim in [*DIMS, 1]:
        actual = await invoke("embed", input=DOC, model=GEMMA, output_dim=dim)
        assert actual["dimension"] == dim and actual["full_dimension"] == 768
        assert actual["raw_norm"] == base["raw_norm"]
        assert abs(actual["truncated_norm"]-length(full[:dim])) < 1e-14
        assert abs(actual["truncated_raw_norm"] - base["raw_norm"] * length(full[:dim])/length(full)) < 1e-10
        assert abs(length(actual["embedding"])-1) < 1e-7
        maxima.append(delta(actual["embedding"], sliced(full, dim)))
    assert max(maxima) < 3e-8
    dim = 128
    masks = [{"name": "native", "mask": {}}, {"name": "drop", "mask": BLOCK}]
    reference = {"task": "search_query", "text": "春の東京"}
    batch = (await invoke("embed_batch", model=GEMMA, inputs=[DOC, {"input": DOC, "mask": BLOCK}, reference],
                          encoding="f32_base64", output_dim=dim))["items"]
    assert all(row["dimension"] == dim for row in batch)
    args = dict(input=DOC, model=GEMMA, masks=masks, output_dim=dim, encoding="f32_base64",
                reference_texts=[reference], **MASS)
    sweep = await invoke("embed_mask_sweep", **args)
    assert sweep["formatted_text"] == base["formatted_text"] and sweep["resolved_spans"] == base["resolved_spans"]
    assert sweep["reference_texts"] == [batch[-1]["formatted_text"]]
    for i, row in enumerate(sweep["items"]):
        assert row["dimension"] == dim and row["embedding"] == batch[i]["embedding"]
        assert row["truncated_norm"] == batch[i]["truncated_norm"]
        a = sliced(decode(row["embedding"], dim), dim)
        for v, score in zip([batch[0], batch[-1]], [row["cos_vs_native"], row["cos_vs_refs"][0]], strict=True):
            assert abs(score-dot(a, sliced(decode(v["embedding"], dim), dim))) < 1e-14
    compact = await invoke("embed_mask_sweep", **args, return_vectors=False)
    receipt = await invoke("start_mask_sweep_job", **args, return_vectors=False)
    job = await until(lambda: invoke("get_mask_sweep_job", job_id=receipt["job_id"]),
                      lambda x: x["state"] not in ("queued", "running"))
    assert job["state"] == "completed" and job["next_offset"] is None
    for k in ("items", "dimension", "token_count", "formatted_text", "reference_texts", "resolved_spans"):
        assert job[k] == compact[k], k
    assert job["native_summary"]["truncated_norm"] == batch[0]["truncated_norm"]
    for a, b in zip(compact["items"], sweep["items"], strict=True):
        assert "embedding" not in a
        assert all(a[k] == b[k] for k in ("cos_vs_native", "cos_vs_refs", "raw_norm", "truncated_raw_norm"))
    hidden = await invoke("get_mask_sweep_job", job_id=receipt["job_id"], include_resolved_spans=False)
    assert "resolved_spans" not in hidden and all("resolved_spans" not in r for r in hidden["items"])
    return {"max_f32_vector_error": max(maxima), "dimensions": [*DIMS, 1], "sweep_sync_async_equal": True,
            "sweep_refs_match_batch": True, "dimension_128_native": job["native_summary"]}


async def check_tasks(session, call, until):
    invoke = partial(call, session)
    tools = {tool.name: tool for tool in (await session.list_tools()).tools}
    assert len(tools) == 23 and tools["compare_texts"].annotations.readOnlyHint
    params = tools["compare_texts"].inputSchema["properties"]
    assert {"queries", "documents", "texts", "labels", "output_dims", "mask", "span_pairs"} <= set(params)
    assert params["return_vectors"]["default"] is False
    for name in ("embed", "embed_batch", "embed_mask_sweep", "start_mask_sweep_job"):
        assert "output_dim" in tools[name].inputSchema["properties"]
    catalog = (await invoke("list_models"))["models"]
    for bad, message in [({}, "both queries"), ({"queries": [BODY]}, "both queries"),
                         ({"queries": [BODY], "documents": ["b"], "texts": [BODY]}, "Choose texts"),
                         ({"texts": [BODY], "labels": ["q", "r"]}, "labels"),
                         ({"texts": [BODY], "output_dims": [4, 4]}, "distinct"),
                         ({"texts": [BODY], "output_dims": [769]}, "768"),
                         ({"texts": [BODY], "output_dims": [False]}, "output_dims"),
                         ({"texts": [BODY], "output_dims": [0]}, "output_dims"),
                         ({"texts": [{"parts": []}]}, "texts"),
                         ({"texts": [{"text": "x", "task": "wrong"}]}, "task")]:
        await invoke("compare_texts", model=GEMMA, **bad, error=message)
    await invoke("embed", model=GEMMA, input=BODY, task="search_query", error="Unexpected argument")
    await invoke("embed", model="e5", input=BODY, output_dim=385, error="384")
    await invoke("embed", model=GEMMA, input=BODY, output_dim=0, error="output_dim")
    await invoke("embed_mask_sweep", model=GEMMA, input=DOC, masks=[{"name": "bad", "mask": {}}],
                 output_dim=769, error="768")
    assert (await invoke("runtime_status"))["pid"] is None
    formats = {}
    for entry in catalog:
        model = entry["id"]
        formats[model] = await check_formats(invoke, model, entry["text_experiments"])
        baseline = await invoke("compare_texts", model=model, queries=["a"], documents=["a"])
        assert baseline["inference_count"] == 1
        single, = baseline["results"]
        assert single["top1_margin"] == [None] and single["similarity_matrix"] == [[1.0]]
        assert single["dimension"] == MODELS[model]["dimension"]
        print(f"{model}: 12 task/title vs manual pairs bit-equal", flush=True)
    named = await check_named(invoke)
    retrieval = await check_comparison(session, invoke, False)
    clustering = await check_comparison(session, invoke, True)
    dims = await check_dimensions(invoke, until)
    return {"formats": formats, "named": named, "retrieval": retrieval, "clustering": clustering, "mrl": dims}
