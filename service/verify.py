"""Exercise the native engine and MCP service with the pinned CPU artifacts."""
import argparse
import asyncio
import base64
from contextlib import asynccontextmanager, contextmanager
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

from contracts import LOCAL_MODELS, MODELS, ROOT, digest, normalized_item
from experiment_checks import check_text_experiments
from head_checks import check_heads, check_isolation
from mechanism_checks import check_mechanisms
from runtime import Worker, Scheduler, asset_entry, clean_worker_env
from sequence_checks import check_sequences, check_dense, check_edges, start_sequence_job, resume_sequence_job
from storage import Storage
from task_checks import check_tasks
import runtime

sys.path.insert(0, str(ROOT / "experiments"))
from multimodal import audio, image, video  # reuse the tracked synthetic fixtures


def media_examples():
    return [
        ("image", "image/png", image((255, 0, 0))),
        ("audio", "audio/wav", audio(440)),
        ("video", "video/mp4", video("blue")),
    ]


def b64(data):
    return base64.b64encode(data).decode("ascii")


def span(position):
    return {"kind": "range", "start": position, "end": position + 1}


def rule(action, layers, heads, query, key):
    return {"action": action, "layers": layers, "heads": heads, "query": query, "key": key}


def probe(layer, head, query, key):
    return {"layer": layer, "head": head, "query": query, "key": key}


def max_delta(left, right):
    assert len(left) == len(right)
    return max(abs(a - b) for a, b in zip(left, right))


def assert_parity(left, right):
    delta = max_delta(left, right)
    assert delta <= 3e-6, delta
    return delta


@contextmanager
def engine(binary, assets, model, media=False, *, threads=4, repack=True, trace_dir=None, reference_weights=None):
    spec = MODELS[model]
    with tempfile.TemporaryDirectory(prefix="emb-qa-") as directory:
        path = Path(directory)
        uds = str(path / "llama.sock")
        limit = str(spec["max_tokens"])
        weights = reference_weights if reference_weights is not None else assets / asset_entry(model)["path"]
        args = [str(binary), "--host", uds, "-m", str(weights), "--embedding",
                "--pooling", spec["pooling"], "--embd-normalize", "2", "-np", "1", "-ngl", "0", "-fa", "off",
                "-t", str(threads), "-tb", str(threads), "-c", limit, "-b", limit, "-ub", limit, "--offline",
                "--no-cache-prompt", "--no-context-shift", "--no-webui", "--log-verbosity", "2"]
        if media:
            args += ["--mmproj", str(assets / asset_entry("embeddinggemma2-media")["path"]), "--no-mmproj-offload", "--video-fps", "2"]
        else:
            args += ["--no-mmproj"]
        if not repack:
            args.append("--no-repack")
        env = clean_worker_env()
        if trace_dir is not None:
            env["GEMMA_CPU_TRACE_DIR"] = str(trace_dir)
        with (path / "worker.log").open("w") as log:
            process = subprocess.Popen(args, stdout=log, stderr=log, env=env, start_new_session=True)
            try:
                with httpx.Client(transport=httpx.HTTPTransport(uds=uds), base_url="http://localhost", timeout=120) as client:
                    wait_http(client, process, "/health")
                    yield client
            except BaseException:
                print((path / "worker.log").read_text()[-10000:], file=sys.stderr)
                raise
            finally:
                stop(process)


def stop(process, *, crash=False, worker_pid=None):
    if process.poll() is None:
        if crash:
            if worker_pid:
                try:
                    os.killpg(worker_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.kill()
        else:
            process.terminate()
    try:
        process.wait(15)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(5)


def wait_http(client, process, endpoint):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and process.poll() is None:
        try:
            if client.get(endpoint, timeout=1).is_success:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError(f"Local service did not become ready, exit={process.poll()}")


def post(client, endpoint, body):
    response = client.post(endpoint, json=body)
    assert response.is_success, response.text
    return response.json()


def check_plane(client, model):
    """Recompute one head's statistics independently from the original edge probes."""
    body = {"parts": [{"type": "text", "text": "a"}], "layout_namespace": "qa-plane",
            "max_tokens": MODELS[model]["max_tokens"]}
    n = post(client, "/local/layout", body)["token_count"]
    assert 2 <= n <= 4  # At most 16 private probes.
    body.update(attention_stats=True, probes=[probe(0, 0, q, k) for q in range(n) for k in range(n)])
    native = {}
    maximum = 0
    patterns = {
        "native": lambda q, k: model != "qwen3" or k <= q,
        "causal": lambda q, k: k <= q,
        "reverse_causal": lambda q, k: k >= q,
        "self_only": lambda q, k: k == q,
        "hollow": lambda q, k: k != q,
        "drop_bos": lambda q, k: native[q, k] and (k != 0 or q == 0),
        "drop_eos": lambda q, k: native[q, k] and (k != n-1 or q == n-1),
        "window": lambda q, k: abs(k-q) <= 1,
    }
    for name, expected in patterns.items():
        options = {"window_size": 1} if name == "window" else {}
        result = post(client, "/local/embedding", {**body, "preset": name, **options})
        probs = {}
        for p in result["probes"]:
            q, k = p["query"], p["key"]
            if name == "native":
                native[q, k] = p["allowed"]
            assert p["allowed"] == expected(q, k), (name, p)
            assert p["allowed"] or p["probability"] == 0
            probs[q, k] = p["probability"]
        for q in range(n):
            assert abs(math.fsum(probs[q, k] for k in range(n)) - 1) < 1e-6
        summary = result["attention_stats"][0]
        values = {
            "mean_first": math.fsum(probs[q, 0] for q in range(n)) / n,
            "mean_last": math.fsum(probs[q, n-1] for q in range(n)) / n,
            "mean_self": math.fsum(probs[q, q] for q in range(n)) / n,
            "mean_entropy": -math.fsum(p * math.log(p) for p in probs.values() if p > 0) / n,
        }
        maximum = max(maximum, *(abs(summary[key] - value) for key, value in values.items()))
    assert maximum <= 1e-7, maximum
    return {"tokens": n, "presets": len(patterns), "summary_max_abs_error": maximum}


def native_checks(assets, release):
    stock = assets / "llama-b12110/llama-server"
    patched = release / "llama-server"
    evidence = {}
    text = "query: 日本語の埋め込みと English embeddings"
    text_part = {"type": "text", "text": text}
    for model, spec in MODELS.items():
        body = {"parts": [text_part], "layout_namespace": "qa-text", "max_tokens": spec["max_tokens"]}
        with engine(stock, assets, model) as client:
            stock_vector = post(client, "/v1/embeddings", {"input": text})["data"][0]["embedding"]
        with engine(patched, assets, model) as client:
            layout = post(client, "/local/layout", body)
            key = layout["token_count"] - 1
            body = {**body, "layout_id": layout["layout_id"],
                    "probes": [probe(0, 0, 0, key), probe(0, 1, 0, key), probe(1, 0, 0, key)]}
            base = post(client, "/local/embedding", body)
            action = "allow" if model == "qwen3" else "block"
            edit = rule(action, [0], [0], span(0), span(key))
            masked = post(client, "/local/embedding", {**body, "rules": [edit]})
            target, other_head, other_layer = masked["probes"]
            assert target["allowed"] == (action == "allow")
            assert (target["probability"] > 0) == (action == "allow")
            assert target["allowed"] != base["probes"][0]["allowed"]
            assert other_head == base["probes"][1]
            assert other_layer["allowed"] == base["probes"][2]["allowed"]
            assert max_delta(base["embedding"], masked["embedding"]) > 0
            invalid = client.post("/local/embedding", json={**body, "rules": [
                rule("block", [0], [0], span(0), {"kind": "all"}),
            ]})
            assert invalid.status_code == 400 and "no visible key" in invalid.text
            restore = post(client, "/local/embedding", body)
            assert restore["embedding"] == base["embedding"]
            # Opposite rules targeting exactly the same edge are ordered.
            reverse = {**edit, "action": "block" if action == "allow" else "allow"}
            last_wins = post(client, "/local/embedding", {**body, "rules": [reverse, edit]})
            assert last_wins["embedding"] == masked["embedding"]
            evidence[model] = {
                "dimension": len(stock_vector), "tokens": layout["token_count"],
                "stock_max_abs_error": assert_parity(stock_vector, base["embedding"]),
                "native_target": base["probes"][0], "edited_target": target,
                "edited_vector_max_delta": max_delta(base["embedding"], masked["embedding"]),
                "edge_probes": check_plane(client, model),
            }
            assert len(stock_vector) == spec["dimension"]
        print(f"Native text parity and attention passed for {model}", flush=True)

    parts, legacy = [text_part], [text_part]
    for i, (kind, mime, data) in enumerate(media_examples(), 1):
        encoded = b64(data)
        parts.append({"type": kind, "media_id": f"fixture-{i}", "data": encoded})
        if kind == "image":
            legacy.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{encoded}"}})
        else:
            legacy.append({"type": f"input_{kind}", f"input_{kind}": {"data": encoded}})
    tail = {"type": "text", "text": " media examples / メディアの例"}
    parts.append(tail)
    legacy.append(tail)
    with engine(stock, assets, "embeddinggemma2", media=True) as client:
        stock_vector = post(client, "/v1/embeddings", {"input": [{"content": legacy}]})["data"][0]["embedding"]
    with engine(patched, assets, "embeddinggemma2", media=True) as client:
        body = {"parts": parts, "layout_namespace": "qa-media", "max_tokens": 2048}
        layout = post(client, "/local/layout", body)
        spans = layout["spans"]
        assert [part["start"] for part in spans] == [0, *[part["end"] for part in spans[:-1]]]
        assert spans[-1]["end"] == layout["token_count"]
        query = next(part["start"] for part in spans if part["parts"] == [4] and part["modality"] == "text")
        targets = {kind: next(part["start"] for part in spans if part["modality"] == kind
                              and part["parts"] == [i]) for i, kind in enumerate(("image", "audio", "video"), 1)}
        assert len([part for part in spans if part["modality"] == "video" and part["parts"] == [3]]) >= 2
        body["probes"] = [probe(layer, head, query, key) for key in targets.values()
                          for layer, head in ((0, 0), (0, 1), (5, 0))]
        base = post(client, "/local/embedding", body)
        rules = [rule("block", [0, 5], [0], {"kind": "part", "part": 4},
                      {"kind": "modality", "modality": kind}) for kind in targets]
        masked = post(client, "/local/embedding", {**body, "rules": rules})
        for baseline, edited in zip(base["probes"], masked["probes"]):
            assert baseline["allowed"] and baseline["probability"] > 0
            if edited["head"] == 0:
                assert not edited["allowed"] and edited["probability"] == 0
            else:
                assert baseline == edited
        # All heads and layers share each distinct native attention plane.
        all_layers = post(client, "/local/embedding", {**body, "rules": [
            rule("block", "all", "all", {"kind": "part", "part": 4}, {"kind": "modality", "modality": "image"}),
        ]})
        assert all(not p["allowed"] and p["probability"] == 0 for p in all_layers["probes"][:3])
        evidence["embeddinggemma2_mixed"] = {
            "tokens": layout["token_count"], "modality_targets": targets, "text_query": query,
            "stock_max_abs_error": assert_parity(stock_vector, base["embedding"]),
            "edited_vector_max_delta": max_delta(base["embedding"], masked["embedding"]),
            "native": base["probes"], "edited": masked["probes"], "all_layers": all_layers["probes"][:3],
        }
    print(f"{MODELS['embeddinggemma2']['name']} image/audio/video parity and local/global attention passed", flush=True)
    return evidence


@asynccontextmanager
async def mcp_client(url):
    async with httpx.AsyncClient(timeout=httpx.Timeout(30, read=300), trust_env=False) as client:
        async with streamable_http_client(url, http_client=client, terminate_on_close=False) as (read, write, _):
            async with ClientSession(read, write) as session:
                initialized = await session.initialize()
                yield session, initialized.serverInfo.version


async def call(session, name, *, error=None, **args):
    response = await session.call_tool(name, args)
    if error:
        assert response.isError and error in str(response.content), response
        return
    assert not response.isError and response.structuredContent is not None, response
    return response.structuredContent


async def until(get, predicate, timeout=45):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = await get()
        if predicate(value):
            return value
        await asyncio.sleep(0.2)
    raise TimeoutError("Condition not met during verification")


def choose_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def service_checks(assets, release, items):
    with tempfile.TemporaryDirectory(prefix="embedding-mcp-qa-") as tmp:
        directory = Path(tmp)
        port = choose_port()
        url = f"http://127.0.0.1:{port}"
        log_path = directory / "service.log"

        def start(ttl=86400):
            with log_path.open("a") as log:
                process = subprocess.Popen([
                    sys.executable, str(ROOT / "service/main.py"), "--worker", str(release), "--assets", str(assets),
                    "--state-dir", str(directory / "state"), "--runtime-dir", str(directory / "runtime"),
                    "--port", str(port), "--idle-seconds", "2", "--job-ttl-seconds", str(ttl),
                ], stdout=log, stderr=log, start_new_session=True)
            try:
                with httpx.Client(base_url=url, trust_env=False) as client:
                    wait_http(client, process, "/healthz")
            except BaseException:
                stop(process)
                raise
            return process

        process = start()
        try:
            proxy_id = "4cfb811d-0b65-4673-a74a-ed416e0a59f5"
            async with httpx.AsyncClient(base_url=url, timeout=2, trust_env=False) as client:
                for method in ("GET", "HEAD"):
                    response = await client.request(method, "/mcp", headers={"Accept": "text/event-stream"})
                    assert response.status_code == 405 and response.headers.get("allow") == "POST"
                assert (await client.get("/mcp", headers={"Origin": "https://example.invalid"})).status_code == 403
                assert (await client.get("/mcp", headers={"Host": "example.invalid"})).status_code == 421
                catalog = await client.get("/models.json")
                assert catalog.status_code == 200 and catalog.headers["cache-control"] == "no-store"
                assert (await client.post("/models.json", json={})).status_code == 405
                traced = await client.post("/mcp", headers={
                    "Accept": "application/json, text/event-stream", "X-Embedding-Caddy-Request-ID": proxy_id,
                }, json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "list_models"}})
                assert traced.status_code == 200 and not traced.json()["result"]["isError"]
            async with mcp_client(url + "/mcp") as (session, version):
                schemas = {tool.name: tool.inputSchema for tool in (await session.list_tools()).tools}
                assert len(schemas) == 23 and "get_mask_sweep_job" in schemas and "tokenize" in schemas
                assert (await call(session, "runtime_status"))["pid"] is None
                models = (await call(session, "list_models"))["models"]
                assert len(models) == 6
                public_models = catalog.json()["models"]
                assert [model["id"] for model in public_models] == [model["id"] for model in models if model["weights_present"]]
                assert all(set(model) == {"id", "name", "dimension", "max_tokens", "modalities"} for model in public_models)

                model_ids = {model["id"] for model in models}
                assert model_ids == {"e5", "minilm", "qwen3", "embeddinggemma2",
                                     "text-embedding-3-small", "text-embedding-3-large"}
                for entries in (models, public_models):
                    target = next(m for m in entries if m["id"] == "embeddinggemma2")
                    assert target["name"] == "EmbeddingGemma 2" and target["dimension"] == 768
                calls_without_model = {
                    "inspect_input": {"input": "qa"},
                    "compare_texts": {"texts": ["qa"]},
                    "embed": {"input": "qa"},
                    "embed_batch": {"inputs": ["qa"]},
                    "embed_mask_sweep": {"input": "qa", "masks": [{"name": "v1", "mask": {}}]},
                    "start_mask_sweep_job": {"input": "qa", "masks": [{"name": "v1", "mask": {}}]},
                    "embed_set": {"inputs": ["qa"]},
                    "inspect_sequence_set": {"sequences": [["qa"]]},
                    "embed_sequence_set": {"sequences": [["qa"]]},
                    "submit_embedding_job": {"inputs": ["qa"], "idempotency_key": "qa-missing-model"},
                }
                assert {name for name, s in schemas.items() if "model" in s["properties"]} == set(calls_without_model)
                for name, arguments in calls_without_model.items():
                    schema = schemas[name]
                    model_schema = schema["properties"]["model"]
                    assert "model" in schema["required"] and "default" not in model_schema
                    if name.endswith("_sequence_set"):
                        assert model_schema["const"] == "embeddinggemma2"
                    elif name in ("embed_mask_sweep", "start_mask_sweep_job"):
                        assert set(model_schema["enum"]) == set(LOCAL_MODELS)
                    else:
                        assert set(model_schema["enum"]) == model_ids
                    await call(session, name, error="model", **arguments)
                    await call(session, name, model="gemma2", error="embeddinggemma2", **arguments)
                log_probe = "qa-payload-must-stay-out-of-logs"
                unknown_tool = "qa-unknown-tool-must-stay-out-of-logs"
                await call(session, "embed", model="unknown", input=log_probe, error="model")
                await call(session, unknown_tool, error="Unknown tool")
                status = await call(session, "runtime_status")
                assert status["pid"] is None and status["interactive_queued"] == 0 and not status["job_counts"]

                original = "日本語の埋め込み"
                layout = await call(session, "inspect_input", model="minilm", input=original)
                warm = await call(session, "runtime_status")
                mask = {"layout_id": layout["layout_id"], "rules": [rule("block", [0], [0], span(0), span(1))]}
                await call(session, "embed", model="minilm", input="different", mask=mask, error="layout_id")
                batch = await call(session, "embed_batch", model="minilm", inputs=[
                    original, "", {"input": original, "mask": mask},
                ])
                assert [item["index"] for item in batch["items"]] == [0, 1, 2]
                base, bad, edited = batch["items"]
                assert base["mask_id"] is None and bad["error"]["code"] == "invalid_input" and edited["mask_id"]
                assert max_delta(base["embedding"], edited["embedding"]) > 0

                set_inputs = ["白い猫", "黒い犬"]
                members = (await call(session, "embed_batch", model="minilm", inputs=set_inputs))["items"]
                summed = [a + b for a, b in zip(*(item["embedding"] for item in members), strict=True)]
                norm = math.sqrt(math.fsum(value * value for value in summed))
                combined = await call(session, "embed_set", model="minilm", inputs=[*set_inputs, set_inputs[0]])
                reordered = await call(session, "embed_set", model="minilm", inputs=set_inputs[::-1])
                assert combined["input_count"] == 3 and reordered["input_count"] == 2
                assert combined == {**reordered, "input_count": 3}
                assert (combined["member_count"], combined["aggregation"]) == (2, "mean_l2")
                assert_parity(combined["embedding"], [value / norm for value in summed])
                swapped = await call(session, "embed_set", model="minilm", inputs=["白い犬", "黒い猫"])
                assert swapped["set_id"] != combined["set_id"]
                assert swapped["embedding"] != combined["embedding"]
                await call(session, "embed_set", model="minilm", inputs=[], error="inputs")
                await call(session, "embed_set", model="minilm", inputs=[original, "text " * 256], error="invalid_input")

                logs = log_path.read_text()
                prefix = "INFO __main__ mcp_tool_call "
                events = [json.loads(line.removeprefix(prefix)) for line in logs.splitlines() if line.startswith(prefix)]
                assert log_probe not in logs and unknown_tool not in logs
                assert len({event["request_id"] for event in events}) == len(events)
                proxied = next(event for event in events if event["request_id"] == proxy_id)
                assert proxied["ingress"] == "caddy" and proxied["tool"] == "list_models" and not proxied["is_error"]
                assert any(event["tool"] == "embed" and event["is_error"] and "model" not in event for event in events)
                assert any(event["tool"] == "unknown" and event["is_error"] for event in events)
                partial = next(event for event in events if event["tool"] == "embed_batch" and event["outcome"] == "item_errors")
                assert partial["ingress"] == "loopback" and partial["model"] == "minilm" and not partial["is_error"]
                assert (partial["items"], partial["item_errors"]) == (3, 1)
                cold = next(event for event in events if event["tool"] == "inspect_input" and event["outcome"] == "ok")
                assert 0 <= cold["queue_wait_ms"] and cold["worker_prepare_ms"] > partial["worker_prepare_ms"]
                assert 0 < cold["worker_request_ms"] <= cold["duration_ms"]
                assert (await call(session, "runtime_status"))["pid"] == warm["pid"]
                idle = await until(lambda: call(session, "runtime_status"), lambda r: r["pid"] is None, timeout=8)
                assert idle["last_unload"]["reason"] == "idle"
                assert (await call(session, "embed", model="minilm", input=original))["embedding"] == base["embedding"]
                reloaded = await call(session, "runtime_status")
                assert reloaded["pid"] != warm["pid"]

                gemma_text = await call(session, "embed", model="embeddinggemma2", input=original)
                gemma_before = await call(session, "runtime_status")
                assert gemma_text["model"] == gemma_before["model"] == "embeddinggemma2"
                single_set = await call(session, "embed_set", model="embeddinggemma2", inputs=[original])
                assert single_set["model"] == "embeddinggemma2"
                assert_parity(single_set["embedding"], gemma_text["embedding"])
                job = await call(session, "submit_embedding_job", model="embeddinggemma2", inputs=[original],
                                 idempotency_key="qa-embeddinggemma2", encoding="float")
                completed = await until(lambda: call(session, "embedding_job_status", job_id=job["job_id"]),
                                        lambda info: info["state"] in ("completed", "failed"))
                assert completed["state"] == "completed" and completed["model"] == "embeddinggemma2"
                saved = (await call(session, "embedding_job_results", job_id=job["job_id"]))["items"][0]
                assert saved["model"] == "embeddinggemma2" and saved["embedding"] == gemma_text["embedding"]
                assert not gemma_before["media_profile"]
                mixed = {"parts": [{"type": "text", "text": original}]}
                for kind, mime, data in media_examples():
                    registered = await call(session, "register_media", mime_type=mime, data_base64=b64(data))
                    mixed["parts"].append({"type": kind, "media_id": registered["media_id"]})
                mixed_layout = await call(session, "inspect_input", model="embeddinggemma2", input=mixed)
                assert {"text", "image", "audio", "video"}.issubset({part["modality"] for part in mixed_layout["spans"]})
                all_positions = {"kind": "all"}
                for options in ({"pooling_override": "first"}, {"position_ids": [0]}, {"layer_probe_layers": [0]},
                                {"mask": {"rules": [{"bias": -2, "query": all_positions, "key": all_positions}]}},
                                {"mask": {"rules": [{"action": "block", "query": {"char_span": [0, 1]},
                                                     "key": all_positions}]}}):
                    await call(session, "embed", model="embeddinggemma2", input=mixed, error="unsupported_modality",
                               **options)
                gemma_after = await call(session, "runtime_status")
                assert gemma_after["media_profile"] and gemma_after["pid"] != gemma_before["pid"]
                assert (await call(session, "embed", model="embeddinggemma2", input=original))["embedding"] == gemma_text["embedding"]
                assert (await call(session, "runtime_status"))["pid"] == gemma_after["pid"]

                # Text must also work on a process that has previously served media.
                pending = await start_sequence_job(session, call, until)
                worker_pid = (await call(session, "runtime_status"))["pid"]
            stop(process, crash=True, worker_pid=worker_pid)
            process = start()
            async with mcp_client(url + "/mcp") as (session, _):
                packed = await resume_sequence_job(session, call, until, pending)
                args = {"model": "minilm", "inputs": [f"埋め込み {i % 17}" for i in range(items)], "idempotency_key": "qa-restart"}
                receipt = await call(session, "submit_embedding_job", **args)
                job_id = receipt["job_id"]
                await call(session, "submit_embedding_job", **{**args, "inputs": ["changed"]}, error="idempotency_conflict")
                status = await until(lambda: call(session, "embedding_job_status", job_id=job_id),
                                     lambda r: 3 <= r["done"] < items)
                before = (await call(session, "embedding_job_results", job_id=job_id, limit=3))["items"]
                worker_pid = (await call(session, "runtime_status"))["pid"]
            stop(process, crash=True, worker_pid=worker_pid)

            process = start()
            async with mcp_client(url + "/mcp") as (session, _):
                same = await call(session, "submit_embedding_job", **args)
                assert same["job_id"] == job_id and same["replayed"] and same["done"] >= status["done"]
                restored = (await call(session, "embedding_job_results", job_id=job_id, limit=3))["items"]
                assert restored == before
                final = await until(lambda: call(session, "embedding_job_status", job_id=job_id),
                                    lambda r: r["state"] in ("completed", "failed"), timeout=1200)
                assert final["state"] == "completed" and final["done"] == items and final["expires_at"] - final["finished"] == 86400
                cursor, results = None, []
                while True:
                    page = await call(session, "embedding_job_results", job_id=job_id, cursor=cursor, limit=32)
                    results += page["items"]
                    cursor = page["next_cursor"]
                    if cursor is None:
                        break
                assert [item["index"] for item in results] == list(range(items))
                assert all(item["dimension"] == 384 and len(base64.b64decode(item["embedding"])) == 1536 for item in results)
                assert results[0]["embedding"] == results[17]["embedding"]
                assert results[0]["embedding"] != results[1]["embedding"]
                cancel_args = {**args, "idempotency_key": "qa-cancel"}
                cancel_id = (await call(session, "submit_embedding_job", **cancel_args))["job_id"]
                canceled = await call(session, "cancel_embedding_job", job_id=cancel_id)
                assert canceled["state"] in ("canceling", "canceled")
                await until(lambda: call(session, "embedding_job_status", job_id=cancel_id),
                            lambda r: r["state"] == "canceled")
                await call(session, "embedding_job_results", job_id=cancel_id, cursor=f"{job_id}:1", error="invalid_cursor")
            print(f"MCP resumed {items} items after an abrupt restart", flush=True)
        except BaseException:
            print(log_path.read_text()[-16000:], file=sys.stderr)
            raise
        finally:
            stop(process)

        process = start(ttl=2)
        try:
            async with mcp_client(url + "/mcp") as (session, _):
                expiring = (await call(session, "submit_embedding_job", model="minilm", inputs=["ttl"],
                                       idempotency_key="qa-expiry"))["job_id"]
                finished = await until(lambda: call(session, "embedding_job_status", job_id=expiring),
                                       lambda r: r["state"] == "completed")
                assert finished["expires_at"] - finished["finished"] == 2
                assert (await call(session, "embedding_job_results", job_id=expiring))["items"]
                await asyncio.sleep(2.1)
                await call(session, "embedding_job_results", job_id=expiring, error="job_not_found")
        finally:
            stop(process)
        return {
            "mcp_version": version, "items": items, "done_at_crash_lower_bound": status["done"],
            "packed_job": packed,
            "model_ids": sorted(model_ids), "retired_id_rejected_by": sorted(calls_without_model),
            "replayed_page_sha256": digest(before), "result_sha256": digest(results),
            "default_ttl_seconds": 86400, "verified_short_ttl_seconds": 2, "canceled_job": True,
            "idle_seconds_in_test": 2, "embeddinggemma2_media_tokens": mixed_layout["token_count"],
        }


async def experiment_checks(assets, release, *, mode="experiments", threads=4):
    with tempfile.TemporaryDirectory(prefix="emb-exp-") as tmp:
        path = Path(tmp)
        port = choose_port()
        url = f"http://127.0.0.1:{port}"
        log_path = path / "server.log"
        with log_path.open("w") as log:
            process = subprocess.Popen([
                sys.executable, str(ROOT / "service/main.py"), "--worker", str(release), "--assets", str(assets),
                "--state-dir", str(path / "state"), "--runtime-dir", str(path / "run"), "--port", str(port),
            ], env={**os.environ, "EMBED_MCP_IDLE_SECONDS": "1200", "EMBEDDING_SYNC_TIMEOUT_SEC": "211",
                    "EMBEDDING_THREADS": str(threads),
                    "EMBEDDING_SWEEP_JOB_TTL_SEC": "60" if mode == "heads" else "3"},
                stdout=log, stderr=log, start_new_session=True)
        try:
            with httpx.Client(base_url=url, trust_env=False) as client:
                wait_http(client, process, "/healthz")
            async with mcp_client(url + "/mcp") as (session, _):
                if mode == "sequences":
                    evidence = await check_sequences(session, call)
                    prefix = "INFO __main__ mcp_tool_call "
                    events = [json.loads(line.removeprefix(prefix)) for line in log_path.read_text().splitlines()
                              if line.startswith(prefix)]
                    packed = [e for e in events if e["tool"] == "embed_sequence_set" and not e["is_error"]]
                    assert packed and all(e["inference_count"] == 1 for e in packed)
                    rejected = [e for e in events if e["is_error"]]
                    assert rejected and all(e["inference_count"] == 0 for e in rejected)
                    assert all(e["inference_count"] == 0 for e in events if e["tool"] == "inspect_sequence_set")
                    evidence["observed_calls"] = {"one_forward": len(packed), "errors_before_inference": len(rejected)}
                elif mode == "tasks":
                    evidence = await check_tasks(session, call, until)
                    prefix = "INFO __main__ mcp_tool_call "
                    events = [json.loads(line.removeprefix(prefix)) for line in log_path.read_text().splitlines()
                              if line.startswith(prefix)]
                    counts = [e["inference_count"] for e in events if e["tool"] == "compare_texts" and not e["is_error"]]
                    # Per model one duplicate, named pair, then 5 inputs x 4 MRL widths with and without vectors.
                    assert counts == [1, 1, 1, 1, 2, 5, 5, 5, 5], counts
                    evidence["actual_forward_requests"] = counts
                elif mode == "heads":
                    evidence = await check_heads(session, call, until)
                elif mode == "isolation":
                    evidence = await check_isolation(session, call, threads)
                elif mode == "mechanisms":
                    evidence = await check_mechanisms(session, call, until)
                else:
                    evidence = await check_text_experiments(session, call)
                worker_pid = (await call(session, "runtime_status"))["pid"]
                assert worker_pid is not None
        except BaseException:
            print(log_path.read_text()[-6000:], file=sys.stderr)
            raise
        finally:
            stop(process)
        assert process.returncode == 0 and not Path(f"/proc/{worker_pid}").exists()
        return {**evidence, "worker_reaped_on_sigterm": True}


async def pressure_check(assets, release):
    original = runtime.available_mib
    memory = 8192
    runtime.available_mib = lambda: memory
    try:
        with tempfile.TemporaryDirectory(prefix="emb-pressure-") as directory:
            path = Path(directory)
            storage = Storage(path / "db", 60)
            try:
                worker = Worker(release, assets, path, 4, 1200, 3072)
                async with Scheduler(worker, storage) as scheduler:
                    item = normalized_item("minilm", "Memory pressure test")
                    assert "embedding" in (await scheduler.interactive("minilm", [item]))[0]
                    pid = worker.status()["pid"]
                    memory = 2048
                    scheduler.wake.set()

                    async def status():
                        return scheduler.status()

                    unloaded = await until(status, lambda r: r["phase"] == "unloaded", timeout=8)
                    assert unloaded["last_unload"]["reason"] == "memory_pressure"
                    error = (await scheduler.interactive("minilm", [item]))[0]["error"]
                    assert error["code"] == "memory_pressure"
                    job_id = storage.submit("pressure", "minilm", worker.identity("minilm", False),
                                            [item], "f32_base64")["job_id"]
                    await asyncio.sleep(1.2)
                    assert storage.status(job_id)["state"] == "queued"
                    memory = 8192
                    scheduler.wake.set()

                    async def job():
                        return storage.status(job_id)

                    await until(job, lambda r: r["state"] == "completed")
                    assert worker.status()["pid"] != pid
                    return {"idle_limit_seconds": 1200, "min_available_mib": 3072,
                            "injected_available_mib": [8192, 2048, 8192], "unload_reason": "memory_pressure",
                            "job_resumed": True}
            finally:
                storage.close()
    finally:
        runtime.available_mib = original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("native", "service", "experiments", "mechanisms", "heads", "tasks", "sequences", "all"))
    parser.add_argument("--worker", type=Path, default=ROOT / ".assets/embedding-worker/current")
    parser.add_argument("--assets", type=Path, default=Path(os.environ.get("EMBED_ASSET_CACHE", ROOT / ".assets")))
    parser.add_argument("--items", type=int, default=1000)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if not 32 <= args.items <= 1000:
        parser.error("--items must be between 32 and 1000")
    release, assets = args.worker.resolve(), args.assets.resolve()
    manifest = json.loads((release / "manifest.json").read_text())
    evidence = {"engine": {key: manifest[key] for key in ("version", "artifact_id", "upstream_commit")}}
    if args.mode in ("native", "all"):
        evidence["native"] = native_checks(assets, release)
    if args.mode in ("experiments", "all"):
        evidence["experiments"] = asyncio.run(experiment_checks(assets, release))
    if args.mode in ("mechanisms", "all"):
        evidence["mechanisms"] = asyncio.run(experiment_checks(assets, release, mode="mechanisms"))
    if args.mode in ("tasks", "all"):
        evidence["tasks"] = asyncio.run(experiment_checks(assets, release, mode="tasks"))
    if args.mode in ("sequences", "all"):
        with engine(release / "llama-server", assets, "embeddinggemma2") as client:
            evidence["sequence_reference"] = check_dense(client, post)
            evidence["sequence_edges"] = check_edges(client, post)
        evidence["sequences"] = asyncio.run(experiment_checks(assets, release, mode="sequences"))
    if args.mode in ("heads", "all"):
        evidence["heads"] = asyncio.run(experiment_checks(assets, release, mode="heads"))
        single = asyncio.run(experiment_checks(assets, release, mode="isolation", threads=1))
        single.pop("worker_reaped_on_sigterm")
        assert single == evidence["heads"]["isolation"], "One and four threads produced different results"
        evidence["heads"]["matching_threads"] = [1, 4]
    if args.mode in ("service", "all"):
        evidence["service"] = asyncio.run(service_checks(assets, release, args.items))
        evidence["memory_pressure"] = asyncio.run(pressure_check(assets, release))
    rendered = json.dumps(evidence, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(rendered)
    print(rendered)


if __name__ == "__main__":
    main()
