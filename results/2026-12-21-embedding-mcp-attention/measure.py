"""Measure a warm CPU worker behind a private MCP endpoint. Run with the service venv."""
import argparse
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from experiment_checks import delta, real_embedding
from verify import call, choose_port, mcp_client, stop, wait_http


def peak_mib(pid):
    line = next(s for s in Path(f"/proc/{pid}/status").read_text().splitlines() if s.startswith("VmHWM:"))
    return float(line.split()[1]) / 1024


async def measure(session):
    fixture = json.loads((ROOT / "fixtures/embedding-mcp-v1.json").read_text())
    out = {"threads": 4, "input": fixture["input"], "masks": 32, "sweeps": {}, "long_input": []}
    for entry in (await call(session, "list_models"))["models"]:
        model = entry["id"]
        args = dict(model=model, input=out["input"])
        layout = await call(session, "inspect_input", include_tokens=True, **args)
        layers = [5, 11, 17, 23] if model == "embeddinggemma2" else [0, 1, 2, 3]
        masks = [{"name": f"{p}-{l}-{h}", "mask": {"preset": p, "layers": [l], "heads": [h]}}
                 for p in ("self_only", "causal") for l in layers for h in range(4)]
        warm = await call(session, "embed", **args)
        pid = (await call(session, "runtime_status"))["pid"]
        started = monotonic()
        rows = (await call(session, "embed_mask_sweep", masks=masks, encoding="f32_base64", **args))["items"]
        seconds = monotonic() - started
        assert len({r["mask_id"] for r in rows}) == 32
        assert [r["name"] for r in rows] == [m["name"] for m in masks]
        assert (await call(session, "runtime_status"))["pid"] == pid
        for row in rows:
            real_embedding(row, model)
        repeat = await call(session, "embed", **args)
        assert repeat["embedding"] == warm["embedding"]
        out["sweeps"][model] = {"tokens": layout["token_count"], "seconds": round(seconds, 4),
                                "layers": layers, "heads": [0, 1, 2, 3], "presets": ["self_only", "causal"],
                                "peak_worker_mib": peak_mib(pid), "native_repeated_identically": True}
        print(model, out["sweeps"][model], flush=True)
    out["engine_id"] = warm["engine_id"]
    out["engine_version"] = warm["engine_version"]
    for words in (126, 510, 1022):
        args = {"model": "embeddinggemma2", "input": " red" * words}
        layout = await call(session, "inspect_input", **args)
        pid = (await call(session, "runtime_status"))["pid"]
        row = {"repetitions": words, "tokens": layout["token_count"]}
        base = await call(session, "embed", **args)
        for mode in ("plain", "stats"):
            start = monotonic()
            r = await call(session, "embed", attention_stats=mode == "stats", **args)
            row[mode + "_seconds"] = round(monotonic() - start, 4)
            row[mode + "_peak_worker_mib"] = peak_mib(pid)
            err = delta(real_embedding(r, "embeddinggemma2"), real_embedding(base, "embeddinggemma2"))
            assert err < 1e-5 and r["raw_norm"] == base["raw_norm"]
            if mode == "stats":
                assert len(r["attention_stats"]) == 96
                row["max_abs_error"] = err
        assert (await call(session, "runtime_status"))["pid"] == pid
        out["long_input"].append(row)
        print(words, row, flush=True)
    return out


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    app = args.app.resolve()
    with tempfile.TemporaryDirectory(prefix="attn-qa-") as directory:
        tmp = Path(directory)
        port = choose_port()
        url = f"http://127.0.0.1:{port}"
        command = [sys.executable, str(app/"service/main.py"), "--assets", str(app/".assets"), "--port", str(port),
                   "--state-dir", str(tmp/"db"), "--runtime-dir", str(tmp/"run"), "--threads", "4"]
        with (tmp/"service.log").open("w") as log:
            proc = subprocess.Popen(command, cwd=app, stdout=log, stderr=log, start_new_session=True)
        try:
            with httpx.Client(base_url=url, trust_env=False) as client:
                wait_http(client, proc, "/healthz")
            async with mcp_client(url + "/mcp") as (session, _):
                result = await measure(session)
            args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        except BaseException:
            print((tmp/"service.log").read_text()[-1800:], file=sys.stderr)
            raise
        finally:
            stop(proc)


if __name__ == "__main__":
    asyncio.run(main())
