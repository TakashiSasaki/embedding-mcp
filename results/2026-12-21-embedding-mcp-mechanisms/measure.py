"""Measure a real sweep and the 2,048-row limit through a selected MCP endpoint."""
import argparse
import asyncio
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from verify import call, mcp_client


def high_water(pid):
    path = Path(f"/proc/{pid}/status")
    return int(next(s.split()[1] for s in path.read_text().splitlines() if s.startswith("VmHWM:"))) / 1024


async def measure(args):
    async with mcp_client(args.url) as (session, version):
        status = await call(session, "runtime_status")
        out = {"service": version, "engine_id": status["engine_id"], "sync_timeout_sec": status["sync_timeout_sec"],
               "model": "embeddinggemma2", "input_unit": " red"}
        model = out["model"]
        if args.full_context:
            n = 2048
            text = out["input_unit"] * (n-2)
            start = monotonic()
            row = await call(session, "embed", model=model, input=text, return_token_states_span=[0, n],
                             layer_probe_layers=[5, 11, 17, 23], return_layer_vectors=True, pooling_override="max",
                             span_pairs=[{"name": "all", "query_span": [n-4, n], "key_span": [0, n]}],
                             mask={"preset": "window", "window_size": 128, "layers": [5], "heads": [1]})
            elapsed = monotonic() - start
            states = base64.b64decode(row["token_states"]["data"], validate=True)
            assert row["token_count"] == n and len(states) == n * 512 * 4
            assert len(row["attention_stats"]) == 96 and all(h["span_mass"]["all"] == 1 for h in row["attention_stats"])
            assert all(len(base64.b64decode(p["vector"], validate=True)) == 512 * 4 for p in row["layer_probes"])
            pid = (await call(session, "runtime_status"))["pid"]
            out["full_context"] = {"tokens": n, "state_bytes": len(states), "state_sha256": sha256(states).hexdigest(),
                                   "probe_norms": [p["raw_norm"] for p in row["layer_probes"]], "seconds": elapsed,
                                   "worker_peak_mib": high_water(pid)}
            print(out["full_context"], flush=True)
        if args.masks:
            n = args.tokens
            text = out["input_unit"] * (n-2)
            layout = await call(session, "inspect_input", model=model, input=text)
            pid = (await call(session, "runtime_status"))["pid"]
            assert layout["token_count"] == n
            radii = [i * 8 for i in range(args.masks)]
            masks = [{"name": f"radius-{r}", "mask": {"preset": "window", "window_size": r}} for r in radii]
            start = monotonic()
            response = await call(session, "embed_mask_sweep", model=model, input=text, masks=masks, return_vectors=False,
                                  layer_probe_layers=[5, 11, 17, 23], pool_span=[n-16, n-1])
            elapsed = monotonic() - start
            rows = response["items"]
            assert not response.get("partial") and len(rows) == len(masks), (elapsed, response.get("remaining_indices"))
            assert all("error" not in r and "embedding" not in r and -1 <= r["cos_vs_native"] <= 1 for r in rows)
            assert len({r["mask_id"] for r in rows}) == len(masks)
            assert pid == (await call(session, "runtime_status"))["pid"]
            out["window_sweep"] = {"tokens": n, "seconds": elapsed, "worker_peak_mib": high_water(pid),
                                   "radii": radii, "completed": len(rows), "cos_vs_native": [r["cos_vs_native"] for r in rows],
                                   "raw_norm": [r["raw_norm"] for r in rows], "over_80_seconds": elapsed > 80}
            print(out["window_sweep"], flush=True)
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="MCP endpoint on this host, including /mcp")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--full-context", action="store_true")
    parser.add_argument("--masks", type=int, default=16, choices=range(33))
    parser.add_argument("--tokens", type=int, default=1024, choices=(768, 1024, 1536, 2048))
    asyncio.run(measure(parser.parse_args()))
