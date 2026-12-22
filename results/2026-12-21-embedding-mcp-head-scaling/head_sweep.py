"""Example MCP client. Sweep the 96 EmbeddingGemma 2 heads and a BOS-only control."""
import argparse
import asyncio
import csv
from functools import partial
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from contracts import canonical, digest
from verify import call, mcp_client

MODEL = "embeddinggemma2"


def options(model):
    masks = [{"name": f"L{layer}H{head}", "mask": {"head_scales": [
                 {"layers": [layer], "query_heads": [head], "scale": 0.0}]}}
             for layer in range(model["layers"]) for head in range(model["heads"])]
    masks.append({"name": "L23H1_bos_only", "mask": {"rules": [
        {"layers": [23], "query_heads": [1], "action": "block", "query": {"kind": "all"},
         "key": {"special": "bos", "invert": True}}]}})
    return {"model": MODEL, "input": "東京の桜は春に満開になる。", "masks": masks, "return_vectors": False,
            "reference_texts": ["春の東京", "桜が満開になる季節"], "layer_probe_layers": [5, 11, 17, 23],
            "span_pairs": [{"name": "tokyo_to_sakura", "query_span": {"match_text": "東京"},
                            "key_span": {"match_text": "桜"}}], "span_pairs_granularity": "summary"}


async def sweep(url, receipt):
    async with mcp_client(url) as (session, version):
        invoke = partial(call, session)
        model = next(m for m in (await invoke("list_models"))["models"] if m["id"] == MODEL)
        f = model["text_experiments"]
        request = options(model)
        assert f["head_scales"] and f["native_summary"] and f["include_resolved_spans"]
        assert "summary" in f["span_pairs_granularity"] and len(request["masks"]) <= f["max_async_sweep"]
        status = await invoke("runtime_status")
        identity = {"engine_id": status["engine_id"], "request_sha256": digest(request)}
        if receipt.exists():
            saved = json.loads(receipt.read_text())
            assert all(saved[k] == v for k, v in identity.items())
        else:
            job = await invoke("start_mask_sweep_job", **request)
            saved = {**identity, "job_id": job["job_id"], "started": time.time()}
            receipt.parent.mkdir(exist_ok=True, parents=True)
            with os.fdopen(os.open(receipt, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as handle:
                handle.write(canonical(saved))
        get = partial(invoke, "get_mask_sweep_job", job_id=saved["job_id"], include_resolved_spans=False)
        while True:
            poll = await get(limit=1)
            print(poll["state"], poll["completed_count"], "/", poll["total"], flush=True)
            if poll["state"] in ("completed", "partial", "failed"):
                break
            await asyncio.sleep(3)
        items, pages, offset = [], 0, 0
        while offset is not None:
            page = await get(offset=offset, limit=f["max_compact_page"])
            items.extend(page["items"])
            pages += 1
            offset = page["next_offset"]
        assert all("resolved_spans" not in item and "embedding" not in item for item in items)
        assert all(i == item["index"] and request["masks"][i]["name"] == item["name"]
                   for i, item in enumerate(items))
        return {"mcp_version": version, "engine_version": status["engine_version"], "engine_id": status["engine_id"],
                "model_sha256": model["model_sha256"], "threads": status["threads"], "input": request["input"],
                "reference_texts": request["reference_texts"], "request_sha256": identity["request_sha256"],
                "elapsed_including_poll_sec": time.time() - saved["started"], "result_pages": pages,
                "last_page_bytes": len(canonical(page).encode()),
                **{k: poll[k] for k in ("state", "completed_count", "remaining_indices", "native_summary")},
                **({"error": poll["error"]} if "error" in poll else {}), "items": items}


def write_csv(path, results):
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["condition", "layer", "query_head", "attention_type", "raw_norm", "cos_vs_native",
                      "cos_distance", "cos_vs_ref_0", "cos_vs_ref_1", "probe_L5", "probe_L11", "probe_L17",
                      "probe_L23", "tokyo_to_sakura_mean_all", "tokyo_to_sakura_mean_full", "tokyo_to_sakura_mean_sliding"])
        native = results["native_summary"]
        out.writerow(["native", "", "", "", native["raw_norm"], 1, 0, *native["cos_vs_refs"],
                      *(p["raw_norm"] for p in native["layer_probes"]), "", "", ""])
        for row in results["items"]:
            layer, head = (23, 1) if row["name"] == "L23H1_bos_only" else divmod(row["index"], 4)
            attention = "full" if layer in (5, 11, 17, 23) else "sliding"
            out.writerow([row["name"], layer, head, attention, row["raw_norm"],
                          row["cos_vs_native"], 1-row["cos_vs_native"], *row["cos_vs_refs"],
                          *(p["raw_norm"] for p in row["layer_probes"]),
                          *(row["attention_stats"][key]["tokyo_to_sakura"]
                            for key in ("mean_all", "mean_full", "mean_sliding"))])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18765/mcp")
    parser.add_argument("--receipt", type=Path, required=True, help="Local checkpoint for resuming the same job")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--csv", type=Path, help="Optional table with the baseline, all heads and BOS control")
    args = parser.parse_args()
    results = asyncio.run(sweep(args.url, args.receipt))
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    if results["state"] != "completed" or any("error" in row for row in results["items"]):
        sys.exit("See saved result for item errors and remaining_indices")
    if args.csv:
        write_csv(args.csv, results)
    print("Result pages:", results["result_pages"])
