"""Compare GEMM/GEMV tail cases on EmbeddingGemma 2. Requires the local worker build tree."""
import argparse
import base64
from hashlib import sha256
import json
import math
from pathlib import Path
import shlex
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from experiment_checks import delta
from head_checks import GEMMA, TARGET
from verify import engine, post, rule

ASSETS = ROOT / ".assets"
IDS = [31414, 236945, 241744, 237048, 238868, 237000, 240022, 237857, 26599, 236924]
SAMPLES = [("", ""), ("猫。", ""), (" red" * 13, ""), ("", "猫。"), ("猫", "猫"),
           ("猫。", " red"), ("猫。", " red" * 2), ("猫。", " red" * 11)]
LAYERS = (0, 7, 8, 23)
NODES = ("attn_norm", "Qcur", "Kcur", "Vcur", "Qcur_pos", "Kcur_pos", "Vcur_normed", "mask", "kq",
         "kq_soft_max", "kqv", "kqv_out", "attn_post_norm", "attn_out", "ffn_norm", "ffn_up",
         "ffn_gate", "ffn_out", "pe_in", "l_out")


def instrument(worker, manifest, tmp):
    """Recompile one translation unit and relink a disposable CPU-only copy, never the release."""
    build = ASSETS / "mcp-build" / ("build-" + manifest["patch_sha256"][:16])
    for lib in worker.iterdir():
        if lib.name == "llama-server" or (lib.name.startswith("lib") and not lib.name.startswith("libllama.so")):
            shutil.copy2(lib, tmp / lib.name)
    entry = next(x for x in json.loads((build / "compile_commands.json").read_text())
                 if x["file"].endswith("/llama-context.cpp"))
    source = Path(entry["file"]).read_text()
    start = source.index("static bool local_attention_eval(")
    offset = source.index("    for (const auto & output : request.layer_outputs)", start)
    hook = Path(__file__).with_name("trace.inc").read_text()
    cpp = tmp / "llama-context.cpp"
    cpp.write_text(source[:offset] + hook + source[offset:])
    args = shlex.split(entry["command"])
    obj = str(tmp / "llama-context.cpp.o")
    args[args.index("-o") + 1] = obj
    args[args.index("-c") + 1] = str(cpp)
    subprocess.run(args, cwd=entry["directory"], check=True)
    args = shlex.split((build / "src/CMakeFiles/llama.dir/link.txt").read_text())
    args[args.index("CMakeFiles/llama.dir/llama-context.cpp.o")] = obj
    args[args.index("-o") + 1] = str(tmp / "libllama.so.0")
    subprocess.run(args, cwd=build / "src", check=True)
    return tmp / "llama-server"


def extract(directory, n, start, node, layer):
    """Extract only the isolated tokens. Check actual mask planes and out-of-span probabilities."""
    raw = (directory / f"{n}-{start}-{node}-{layer}").read_bytes()
    x, y, z, w = struct.unpack_from("<4q", raw)
    data = memoryview(raw)[32:].cast("f")
    assert w == 1 and len(data) == x * y * z
    end = start + len(IDS)
    if node in ("Qcur_pos", "Kcur_pos", "Vcur_normed"):
        assert z == n
        return data[x*y*start:x*y*end].tolist()
    assert y == n, (node, x, y, z)
    rows = []
    for h in range(z):
        for q in range(start, end):
            values = data[x*(h*y+q):x*(h*y+q+1)]
            if node == "mask":
                assert all(v == (0 if start <= i < end else -math.inf) for i, v in enumerate(values))
            if node == "kq_soft_max":
                assert all(v == 0 for i, v in enumerate(values) if not start <= i < end)
            rows.extend(values[start:end] if node in ("kq", "kq_soft_max", "mask") else values)
    return rows


def tensor_diffs(directory):
    diffs = {}
    for layer in LAYERS:
        group = diffs[layer] = {}
        for node in NODES:
            a = extract(directory, 12, 1, node, layer)
            b = extract(directory, 14, 3, node, layer)
            errors = [abs(i-j) for i, j in zip(a, b, strict=True)]
            group[node] = {"max_abs": max(errors), "changed": sum(v != 0 for v in errors)}
            if node in ("Qcur", "Kcur", "Vcur") and layer == 0:
                width = len(errors) // len(IDS)
                changed = [t for t in range(len(IDS)) if any(errors[t*width:(t+1)*width])]
                assert changed == [9], changed
                group[node]["changed_relative_tokens"] = changed
    assert diffs[0]["attn_norm"]["max_abs"] == 0
    assert diffs[8]["l_out"]["max_abs"] > 1e-2
    return diffs


def get(client, prefix, suffix, padded):
    body = {"parts": [{"type": "text", "text": prefix + TARGET + suffix}], "max_tokens": 2048,
            "layout_namespace": "gemma-cpu-diagnostic"}
    layout = post(client, "/local/layout", {**body, "include_tokens": True})
    n = layout["token_count"]
    start = layout["tokens"].index("東京")
    end = start + len(IDS)
    assert layout["token_ids"][start:end] == IDS
    span = {"start": start, "end": end}
    query = {"kind": "range", **span}
    rules = [rule("block", "all", "all", query, {"kind": "range", "start": a, "end": b})
             for a, b in ((0, start), (end, n))]
    positions = list(range(n))
    positions[start:end] = range(len(IDS))
    body.update(layout_id=layout["layout_id"], rules=rules, pool_span=span, position_ids=positions,
                return_token_states_span=span, layer_probe_layers=list(range(24)), return_layer_vectors=True,
                span_pairs=[{"query_span": span, "key_span": span}])
    if padded:
        body["pad_gemm_rows"] = True
    row = post(client, "/local/embedding", body)
    assert len(row["attention_stats"]) == 96
    assert all(abs(s["span_mass"][0]-1) < 1e-6 for s in row["attention_stats"])
    return n, start, row


def series(binary, *, threads=4, repack=True, padded=False, trace_dir=None):
    rows = []
    with engine(binary, ASSETS, GEMMA, threads=threads, repack=repack, trace_dir=trace_dir) as client:
        for prefix, suffix in SAMPLES:
            n, start, r = get(client, prefix, suffix, padded)
            values = struct.pack("<768f", *r["embedding"])
            states = base64.b64decode(r["token_states"]["data"])
            probes = b"".join(base64.b64decode(p["vector"]) for p in r["layer_probes"])
            if not rows:
                base = r
            rows.append({"n": n, "start": start, "last": start+len(IDS)-1, "raw_norm": r["raw_norm"],
                         "max_abs": delta(r["embedding"], base["embedding"]),
                         "embedding_sha256": sha256(values).hexdigest(), "states_sha256": sha256(states).hexdigest(),
                         "probes_sha256": sha256(probes).hexdigest()})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=ASSETS / "embedding-worker/current")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    worker = args.worker.resolve()
    binary = worker / "llama-server"
    manifest = json.loads((worker / "manifest.json").read_text())
    default = series(binary)
    assert default == series(binary, threads=1)
    for row in default:
        tail = row["last"] >= row["n"] - row["n"] % 4
        assert (row["max_abs"] > 0.01) == tail
    no_repack = series(binary, repack=False)
    padded = series(binary, padded=True)
    assert padded == series(binary, threads=1, padded=True)
    for row in padded:
        for field in ("embedding_sha256", "states_sha256", "probes_sha256", "raw_norm"):
            assert row[field] == default[0][field], (row["n"], field)
    with tempfile.TemporaryDirectory(prefix="gemma-cpu-") as directory:
        tmp = Path(directory)
        trace = tmp / "trace"
        trace.mkdir()
        instrumented = instrument(worker, manifest, tmp)
        assert series(instrumented, trace_dir=trace) == default
        diffs = tensor_diffs(trace)
    evidence = {"engine": {k: manifest[k] for k in ("version", "upstream_commit", "patch_sha256")},
                "target": TARGET, "target_token_ids": IDS, "prefix_and_suffix": SAMPLES,
                "default": default, "padded": padded, "no_repack": no_repack,
                "identical_threads_1_and_4_default_and_padded": True, "trace_matched_uninstrumented": True,
                "checked_mask_and_zero_outside": LAYERS, "traced_12_vs_14": diffs}
    args.out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    print("Verified 1 vs 4 threads, 4-row tail, pre-RoPE differences, mask planes and padded projections.")


if __name__ == "__main__":
    main()
