"""Measure a staged Linux rootfs release in a fresh, isolated service process."""

import argparse
import asyncio
import math
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import httpx
from measure import measure, save
from sequence_checks import ALL, MODEL, PROBE, paths, vector
from verify import call, choose_port, mcp_client, stop, wait_http


def peak(pid):
    s = Path(f"/proc/{pid}/status").read_text()
    return round(int(re.search(r"VmHWM:\s+(\d+) kB", s).group(1)) / 1024, 2)


async def check(pid, app, url, dest):
    endpoint = url + "/mcp"
    await measure(endpoint, dest / "staged")
    out = {"requests": {}}
    async with mcp_client(endpoint) as (s, version):
        revision = (app.parent / "source-revision.txt").read_text().strip()
        assert version == "0.7.0+local." + revision[:12]

        async def run(name, **args):
            start = time.monotonic()
            res = await s.call_tool("embed_sequence_set", {"model": MODEL, **args})
            elapsed = time.monotonic() - start
            assert not res.isError, str(res.content[0])[:205]
            answer = res.structuredContent
            status = await call(s, "runtime_status")
            assert not status["memory_pressure"] and Path(
                f"/proc/{status['pid']}/exe"
            ).resolve().is_relative_to(app)
            details = {
                key: answer[key]
                for key in (
                    "sequence_count",
                    "token_count",
                    "unit_count",
                    "inference_count",
                    "sequence_token_count",
                )
            }
            assert details["inference_count"] == 1
            details.update(
                elapsed_sec=round(elapsed, 4),
                mcp_text_bytes=len(res.content[0].text.encode()),
                frontend_peak_mib=peak(pid),
                worker_peak_mib=peak(status["pid"]),
            )
            out["requests"][name] = details
            print(name, details, flush=True)
            return answer

        # These input strings are synthetic. No path is opened.
        a = await run("default_100", sequences=paths())
        assert a["sequence_count"] == 100 and a["token_count"] == 1369
        b = await run(
            "full_100_with_probes",
            sequences=paths(),
            attention={"scope": "same_parent", "open_layers_0based": ALL[10:]},
            pooling=["unit_sequence_mean", "token_mean"],
            probes=[PROBE],
            return_sequence_vectors=True,
            return_component_vectors="last",
        )
        assert (
            len(b["contextual_components"]) == 100
            and len(b["sequence_vectors"]) == 100
            and len(b["probes"][0]["block_outputs"]) == 24
        )
        c = await run("closed_256_2048", sequences=[[f"q{i:03}!"] for i in range(256)])
        assert c["token_count"] == 2048 and c["sequence_count"] == 256
        d0 = await run("one_long_2048", sequences=[["a " * 2044 + "a"]], return_sequence_vectors=True)
        regular = await call(s, "embed", model=MODEL, input="/" + ("a " * 2044 + "a"), encoding="f32_base64")
        error = math.dist(vector(regular), vector(d0["sequence_vectors"][0]))
        assert regular["token_count"] == 2048 and error < 3e-6, error
        out["long_l2_vs_single"] = error
        e = await run(
            "open_256_2048",
            sequences=[[f"q{i:03}!"] for i in range(256)],
            attention={"open_layers_0based": ALL},
        )
        assert e["token_count"] == 2048 and e["sequence_count"] == 256
        assert e["pooling"] != c["pooling"]
        high = await run(
            "unit_and_component_vectors",
            sequences=paths()[:60],
            return_sequence_vectors=True,
            include_independent_components=True,
            return_component_vectors="all",
            attention={"scope": "same_parent", "open_layers_0based": ALL},
        )
        assert len(high["contextual_components"]) == 180 and len(high["independent_names"]) == len(
            high["independent_vectors"]
        )
        out["encoding"] = "f32_base64"
        out["max_rss_mib"] = max(
            row["worker_peak_mib"] + row["frontend_peak_mib"] for row in out["requests"].values()
        )
        save(dest / "stage-report.json", out)


def benchmark(app, dest):
    dest.mkdir(parents=True, exist_ok=True)
    port = choose_port()
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(prefix="seq-release-") as temp, (dest / "staged-qa.log").open("w") as log:
        p = Path(temp)
        env = {
            k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "EMBED_ASSET_CACHE")
        }
        process = subprocess.Popen(
            [
                str(app / ".venv/bin/python"),
                str(app / "service/main.py"),
                "--assets",
                str(app / ".assets"),
                "--port",
                str(port),
                "--runtime-dir",
                str(p / "run"),
                "--state-dir",
                str(p / "state"),
            ],
            cwd=app,
            env=env,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            with httpx.Client(base_url=url, trust_env=False) as c:
                wait_http(c, process, "/healthz")
            asyncio.run(check(process.pid, app, url, dest))
        finally:
            stop(process)
        assert process.returncode == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path, help="Staged release's app directory")
    parser.add_argument("--out", required=True, type=Path)
    opts = parser.parse_args()
    benchmark(opts.app.resolve(), opts.out)
