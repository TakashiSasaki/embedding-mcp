"""Fingerprint public v0.3 text fields, including states and attention, for a local build comparison."""
import argparse
import asyncio
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from contracts import ASSET_LOCK, MODELS, digest
from experiment_checks import check_legacy
from verify import call, mcp_client

IGNORED = {"resolved_spans", "engine_id", "engine_version"}


def legacy_fields(data):
    if isinstance(data, dict):
        return {k: legacy_fields(v) for k, v in data.items() if k not in IGNORED}
    if isinstance(data, list):
        return [legacy_fields(v) for v in data]
    return data


def fingerprints(raw):
    models = {}
    for model, values in raw["models"].items():
        layout, plain, masked, instances = values
        models[model] = {
            "model_sha256": layout["model_sha256"], "inputs": list(instances),
            "layout_id": layout["layout_id"], "mask_id": masked["mask_id"],
            "plain_embedding_base64_sha256": sha256(plain["embedding"].encode("ascii")).hexdigest(),
            "legacy_fields_sha256": digest(legacy_fields(values)),
        }
    return {"version": raw["version"], "ignore": sorted(IGNORED), "models": models}


async def capture(url):
    fixture = json.loads((ROOT / "fixtures/embedding-mcp-v1.json").read_text())
    by_hash = {old["model_sha256"]: old for old in fixture["models"].values()}
    async with mcp_client(url) as (session, version):
        invoke = partial(call, session)
        models = {}
        for model in MODELS:
            expected = by_hash[ASSET_LOCK["groups"][model][0]["sha256"]]
            result = await check_legacy(invoke, model, fixture["input"], expected)
            instances = {}
            for text in (fixture["input"], "川のバンク沿いに立つ。川のバンク沿いを歩く。", "A bank is not a river bank. 🌸"):
                args = dict(model=model, input=text)
                layout = await invoke("inspect_input", **args, include_tokens=True)
                scope = {"preset": "window", "window_size": 2, "layers": [0], "heads": [1]}
                masks = [{"name": "plain", "mask": {}}, {"name": "test", "mask": scope}]
                selected = {"start": 1, "end": 3}
                rows = await invoke("embed_mask_sweep", **args, masks=masks, encoding="f32_base64",
                                    attention_stats=True, pool_span=selected, return_token_states_span=selected)
                assert len(rows["items"]) == 2 and all("error" not in row for row in rows["items"])
                instances[text] = [layout, rows["items"]]
            models[model] = [*result, instances]
            print(model, "v1 IDs and vectors matched", flush=True)
    return {"version": version, "models": models}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--before", type=Path, default=Path(__file__).with_name("before.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    current = fingerprints(asyncio.run(capture(args.url)))
    old = json.loads(args.before.read_text())
    assert current["models"] == old["models"]
    args.out.write_text(json.dumps(current, ensure_ascii=False, indent=2) + "\n")
    print("All legacy fields matched", old["version"], current["version"])
