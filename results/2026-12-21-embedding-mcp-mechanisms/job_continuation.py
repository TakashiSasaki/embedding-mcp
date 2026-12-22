"""Re-run the measured window sweep asynchronously across separate MCP sessions."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import monotonic

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from verify import call, choose_port, mcp_client, stop, until, wait_http


async def check(url, reference):
    measured = reference["window_sweep"]
    n = measured["tokens"]
    model = reference["model"]
    masks = [{"name": f"radius-{r}", "mask": {"preset": "window", "window_size": r}}
             for r in measured["radii"]]
    plan = dict(model=model, input=reference["input_unit"] * (n - 2), masks=masks,
                return_vectors=False, layer_probe_layers=[5, 11, 17, 23], pool_span=[n-16, n-1])
    async with mcp_client(url) as (session, version):
        status = await call(session, "runtime_status")
        assert status["engine_id"] == reference["engine_id"]
        assert status["sync_timeout_sec"] == 2 and status["sweep_jobs"]["ttl_sec"] == 10
        short = await call(session, "start_mask_sweep_job", **plan, time_budget_sec=0.001)
        partial = await until(lambda: call(session, "get_mask_sweep_job", job_id=short["job_id"]),
                              lambda job: job["state"] == "partial")
        assert partial["partial"] and partial["remaining_indices"] == list(range(len(masks)))
        # No explicit budget. The server deadline alone must preserve the prefix.
        start = monotonic()
        early = await call(session, "embed_mask_sweep", **plan)
        sync_elapsed = monotonic() - start
        completed = len(early["items"])
        assert early["partial"] and early["completed_count"] == completed
        assert early["remaining_indices"] == list(range(completed, len(masks)))
        print("Automatic partial", completed, "after", sync_elapsed, flush=True)
        start = monotonic()
        receipt = await call(session, "start_mask_sweep_job", **plan)
        job_id = receipt["job_id"]
    # The original stateless HTTP connection is now closed.
    async with mcp_client(url) as (reader, _):
        state = await call(reader, "get_mask_sweep_job", job_id=job_id, limit=1)
        assert state["state"] == "running" and state["expires_at"] is None
        while state["state"] == "running":
            assert monotonic() - start < 900
            await asyncio.sleep(0.5)
            new = await call(reader, "get_mask_sweep_job", job_id=job_id, limit=1)
            assert new["completed_count"] >= state["completed_count"]
            if new["completed_count"] != state["completed_count"]:
                print("Processed", new["completed_count"], "elapsed", round(monotonic() - start, 2), flush=True)
            state = new
        duration = monotonic() - start
        assert state["state"] == "completed" and not state["partial"] and state["completed_count"] == len(masks)
        first = await call(reader, "get_mask_sweep_job", job_id=job_id, limit=3)
        assert first["next_offset"] == 3
    async with mcp_client(url) as (reader, _):
        assert first == await call(reader, "get_mask_sweep_job", job_id=job_id, limit=3)
        rows = []
        while True:
            page = await call(reader, "get_mask_sweep_job", job_id=job_id, offset=len(rows), limit=7)
            rows.extend(page["items"])
            if page["next_offset"] is None:
                break
            assert page["next_offset"] == len(rows)
        assert rows[:3] == first["items"] and len(rows) == len(masks)
        assert all(r["index"] == i and r["name"] == masks[i]["name"] and "embedding" not in r and
                   len(r["layer_probes"]) == 4 for i, r in enumerate(rows))
        assert rows[:completed] == early["items"]
        for key in ("cos_vs_native", "raw_norm"):
            assert [r[key] for r in rows] == measured[key]
        await until(lambda: call(reader, "runtime_status"), lambda s: not s["sweep_jobs"]["retained"], timeout=15)
        await call(reader, "get_mask_sweep_job", job_id=job_id, error="job_not_found")
    return {"service": version, "engine_id": reference["engine_id"], "tokens": n, "sync_timeout_sec": 2,
            "sync_elapsed_sec": sync_elapsed, "sync_partial": True, "sync_completed": completed,
            "async_seconds_including_poll": duration, "async_completed": len(rows),
            "async_short_budget_partial": True, "three_client_sessions": True, "replayed_page_matched": True,
            "summary_matches_https": True, "ttl_after_finish_sec": 10, "job_not_found_after_ttl": True}


def run(args):
    reference = json.loads(args.reference.read_text())
    with tempfile.TemporaryDirectory(prefix="emb-resume-") as tmp:
        path = Path(tmp)
        port = choose_port()
        base = f"http://127.0.0.1:{port}"
        with (path / "server.log").open("w") as log:
            process = subprocess.Popen([
                sys.executable, str(ROOT / "service/main.py"), "--worker", str(args.worker),
                "--assets", str(args.assets), "--port", str(port),
                "--state-dir", str(path / "state"), "--runtime-dir", str(path / "run"),
            ], stdout=log, stderr=log, start_new_session=True,
                env={**os.environ, "EMBEDDING_SYNC_TIMEOUT_SEC": "2", "EMBEDDING_SWEEP_JOB_TTL_SEC": "10"})
        try:
            with httpx.Client(base_url=base, trust_env=False) as client:
                wait_http(client, process, "/healthz")
            result = asyncio.run(check(base + "/mcp", reference))
        except BaseException:
            print((path / "server.log").read_text()[-2400:], file=sys.stderr)
            raise
        finally:
            stop(process)
        assert process.returncode == 0
        args.out.write_text(json.dumps(result, indent=2) + "\n")
        print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=Path, default=ROOT / ".assets/embedding-worker/current")
    parser.add_argument("--assets", type=Path, default=ROOT / ".assets")
    parser.add_argument("--reference", type=Path, default=Path(__file__).with_name("long-sweep.json"))
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
