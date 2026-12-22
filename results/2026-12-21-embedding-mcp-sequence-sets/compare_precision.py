"""Separate physical reduction order, repack, and weight precision on synthetic inputs."""
import argparse
import json
import math
import sys
from hashlib import file_digest
from itertools import pairwise
from pathlib import Path
from statistics import mean

from convert_reference import SOURCE

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from sequence_checks import ALL, MODEL, TARGET, native_layout, paths, unit_mean, vector
from verify import asset_entry, engine, post

F32 = "351a5215d6ec908ee228c3a621dd28445e42dff7a7dc2dee125a2946bc128aff"
TEN = [TARGET] + [["data", str(i % 3), f"f{i:0{3 if i < 3 else 2}}.txt"] for i in range(1, 10)]


def dense(client, rows, opened=False, pad=False):
    packed, layout = native_layout(client, post, rows, [])
    text = "<eos><bos>".join(packed["sequence_set"]["texts"])
    req = {"parts": [{"type": "text", "text": text}], "max_tokens": 2048, "layout_namespace": "manual"}
    original = post(client, "/local/layout", {**req, "include_tokens": True})
    assert original["token_ids"] == layout["token_ids"]
    offsets = layout["offsets"]
    spans = [{"kind": "range", "start": a, "end": b} for a, b in pairwise(offsets)]
    rules, positions = [], []
    for i, span in enumerate(spans):
        positions += list(range(span["end"] - span["start"]))
        if not opened:
            rules.append({"query": span, "key": {"kind": "ranges", "ranges": spans[:i] + spans[i+1:]},
                          "layers": "all", "heads": "all", "action": "block"})
    target = spans[rows.index(TARGET)]
    value = post(client, "/local/embedding", {
        **req, "layout_id": original["layout_id"], "position_ids": positions, "rules": rules,
        "pad_gemm_rows": pad, "pool_span": {"start": target["start"], "end": target["end"]},
        "layer_probe_layers": ALL, "return_layer_vectors": True,
    })
    return value["embedding"], [vector(p) for p in value["layer_probes"]], original["token_count"]


def compare_order(client, opened=False, pad=False):
    start, blocks, count = dense(client, TEN, opened, pad)
    repeated, _, _ = dense(client, TEN, opened, pad)
    end, other, _ = dense(client, TEN[::-1], opened, pad)
    assert start == repeated
    return {"tokens": count, "same_input_repeat_l2": math.dist(start, repeated),
            "target_reversal_l2": math.dist(start, end),
            "block_l2": [math.dist(x, y) for x, y in zip(blocks, other, strict=True)]}


def packed(client, rows, layers):
    body, layout = native_layout(client, post, rows, layers)
    out = post(client, "/local/embedding", body)
    return [unit_mean([vector(r)]) for r in out["layer_probes"]], layout["token_count"]


def compare_packed(client, rows, layers):
    values, count = packed(client, rows, layers)
    reversed_values, _ = packed(client, rows[::-1], layers)
    assert values == reversed_values[::-1]
    return {"tokens": count, "reversal_max_l2": 0.0, "unit_mean_l2": math.dist(unit_mean(values), unit_mean(reversed_values))}


def difference(a, b):
    errors = [math.dist(x, y) for x, y in zip(a, b, strict=True)]
    return {"target_l2": errors[0], "max_l2": max(errors), "mean_l2": mean(errors),
            "unit_mean_l2": math.dist(unit_mean(a), unit_mean(b))}


def measure(release, f32):
    asset = asset_entry(MODEL)
    binary = release / "llama-server"
    assets = ROOT / ".assets"
    model = assets / asset["path"]
    data = {"engine": json.loads((release / "manifest.json").read_text())["version"],
            "bf16_source_sha256": SOURCE, "rows": 100, "target": TARGET, "ten_paths": TEN}
    outputs = {}
    for name, path, sha in (("q8", model, asset["sha256"]), ("fp32", f32, F32)):
        with path.open("rb") as f:
            assert file_digest(f, "sha256").hexdigest() == sha
        item = data[name] = {"sha256": sha, "threads": 4}
        print("Precision control", name, flush=True)
        with engine(binary, assets, MODEL, reference_weights=path) as client:
            item["dense_closed"] = compare_order(client)
            item["dense_open"] = compare_order(client, opened=True)
            item["dense_closed_pad"] = compare_order(client, pad=True)
            item["packed_closed"] = compare_packed(client, TEN, [])
            item["packed_open"] = compare_packed(client, TEN, ALL)
            values, tokens = packed(client, paths(), [])
            individual = []
            for row in paths():
                text = "/" + "/".join(row)
                req = {"parts": [{"type": "text", "text": text}], "layout_namespace": "single", "max_tokens": 2048}
                individual.append(post(client, "/local/embedding", req)["embedding"])
            item["tokens"] = tokens
            item["packed_vs_same_file_solo"] = difference(values, individual)
            assert item["packed_vs_same_file_solo"]["max_l2"] < 3e-6
            outputs[name] = values
    data["q8_vs_fp32_separate_weights"] = difference(outputs["q8"], outputs["fp32"])
    for threads, repack in [(1, True), (4, False)]:
        with engine(binary, assets, MODEL, threads=threads, repack=repack) as client:
            key = f"q8_threads_{threads}_repack_{int(repack)}"
            data[key] = {"threads": threads, "repack": repack, "dense_closed": compare_order(client),
                         "packed_closed": compare_packed(client, TEN, [])}
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("f32", type=Path)
    parser.add_argument("--worker", type=Path, default=ROOT / ".assets/embedding-worker/current")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("precision.json"))
    args = parser.parse_args()
    evidence = measure(args.worker.resolve(), args.f32)
    args.out.write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n")
    print(evidence["q8_vs_fp32_separate_weights"])
