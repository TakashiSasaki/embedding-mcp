"""Fingerprint 0.4 MCP responses with all eight presets and legacy experiment arguments."""
import argparse
import asyncio
from functools import partial
import json
from pathlib import Path
import sys
from typing import get_args

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from contracts import ASSET_LOCK, MODELS, PRESETS, digest
from experiment_checks import check_legacy
from mechanism_checks import named, pair
from verify import call, mcp_client


def fields(value):
    if isinstance(value, dict):
        return {k: fields(v) for k, v in value.items() if k not in ("engine_id", "engine_version")}
    if isinstance(value, (list, tuple)):
        return [fields(v) for v in value]
    return value


async def compare(url):
    fixture = json.loads((ROOT / "fixtures/embedding-mcp-v1.json").read_text())
    previous = {v["model_sha256"]: v for v in fixture["models"].values()}
    async with mcp_client(url) as (session, version):
        invoke = partial(call, session)
        status = await invoke("runtime_status")
        schema = {t.name: t for t in (await session.list_tools()).tools}
        assert len(schema) == 14
        models = {}
        for model in MODELS:
            weights = ASSET_LOCK["groups"][model][0]["sha256"]
            v1 = await check_legacy(invoke, model, fixture["input"], previous[weights])
            presets = [named(p, {"preset": p, **({"window_size": 2} if p == "window" else {})})
                       for p in get_args(PRESETS)]
            text = "A river bank near a bank. 桜の川沿い。"
            query = {"match_text": "bank", "occurrence": 1}
            key = {"match_text": "river"}
            soft = named("bias", {"rules": [{"layers": [0], "query_heads": [1], "query": query,
                                             "key": key, "bias": -2.0}]})
            inputs = dict(model=model, input=text, encoding="f32_base64", pool_span=query,
                          layer_probe_layers=[0, 5], span_pairs=[pair("bank_to_river", query, key)],
                          attention_stats=True, reference_texts=["The river flows."])
            full = await invoke("embed_mask_sweep", **inputs, masks=[*presets, soft], return_layer_vectors=True,
                                return_token_states_span=query)
            compact = await invoke("embed_mask_sweep", **inputs, masks=[presets[0], soft], return_vectors=False,
                                   pooling_override="last", **({"reset_span_positions": query}
                                   if model in ("embeddinggemma2", "qwen3") else {}))
            assert (len(full["items"]), len(compact["items"])) == (9, 2)
            assert all("error" not in r for r in full["items"] + compact["items"])
            models[model] = {"model_sha256": weights, "v1_sha256": digest(fields(v1)),
                             "full_sha256": digest(fields(full)), "compact_sha256": digest(fields(compact))}
            print(model, "verified original v1 IDs and float32 vector digests", flush=True)
        return {"mcp_version": version, "engine_version": status["engine_version"], "presets": list(get_args(PRESETS)),
                "tools": sorted(schema), "models": models, "ignored_fields": ["engine_id", "engine_version"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18765/mcp")
    parser.add_argument("--before", type=Path, default=Path(__file__).with_name("before.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(compare(args.url))
    if args.out.resolve() != args.before.resolve():
        old = json.loads(args.before.read_text())
        for key in ("models", "tools", "presets", "ignored_fields"):
            if key == "models":
                for name in MODELS:
                    for field in old[key][name]:
                        assert old[key][name][field] == result[key][name][field], (name, field)
            assert old[key] == result[key], key
        print("All fingerprints matched", old["engine_version"], result["engine_version"])
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
