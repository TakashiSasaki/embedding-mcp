"""Send synthetic count controls through the MCP SDK or Codex. Never submit a chat turn."""

import argparse
import asyncio
import json
import math
import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from sequence_checks import MODEL, vector
from verify import mcp_client


def cases(tools):
    inputs = [f"/data/{i % 12:02}/f{i:03}.txt" for i in range(100)]
    for n in (16, 17, 100):
        yield f"members{n}", "embed_set", {"inputs": inputs[:n]}
    a = {"action": "allow", "query": {"match_text": "東京"}, "key": {"match_text": "桜"}}
    b = {"action": "block", "query": {"kind": "all"}, "key": {"match_text": "桜"}}
    text = "東京の桜は春に満開になる。"
    for n, last in ((64, a), (64, b), (65, b), (198, b)):
        yield (
            f"rules{n}last{last['action']}",
            "embed",
            {"input": text, "mask": {"rules": [a] * (n - 1) + [last]}},
        )
    yield "guard_members", "embed_set", {"inputs": inputs[:17], "expected_input_count": 17}
    yield "guard_rules", "embed", {"input": text, "mask": {"rules": [a] * 64 + [b], "expected_rule_count": 65}}
    if "allow_chunking" in tools["embed_set"]["properties"]:
        yield "chunk_100", "embed_set", {"inputs": inputs, "expected_input_count": 100, "allow_chunking": True}
    if "embed_sequence_set" in tools:
        yield (
            "packed",
            "embed_sequence_set",
            {
                "sequences": [["red", "jaguar.txt"], ["red", "toyota.txt"]],
                "expected_sequence_count": 2,
                "attention": {"scope": "same_parent", "open_layers_0based": [5, 11]},
            },
        )


def record(result, baselines, label, reply):
    if reply.get("isError"):
        text = (reply.get("content") or [{}])[0].get("text", "")
        error = (reply.get("structuredContent") or {}).get("error")
        if not isinstance(error, dict):
            try:
                decoded = json.loads(text)
            except ValueError:
                decoded = None
            if isinstance(decoded, dict) and isinstance(decoded.get("code"), str):
                error = decoded
            else:
                # The Apps front end can reject a nested argument with plain text.
                # Save field names only, never arbitrary RPC error details.
                message = str(error) + " " + text
                error = {
                    "code": "unstructured_client_or_tool_error",
                    "mentions_expected_rule_count": "expected_rule_count" in message,
                    "mentions_schema": "schema" in message.lower(),
                    "mentions_validation": "validat" in message.lower(),
                }
        entry = {"error": error}
    else:
        x = reply.get("structuredContent") or json.loads(reply["content"][0]["text"])
        entry = {
            k: x[k]
            for k in (
                "set_id",
                "member_count",
                "input_count",
                "count_warnings",
                "rule_count",
                "mask_id",
                "engine_version",
                "sequence_count",
                "inference_count",
                "token_count",
                "chunk_count",
            )
            if k in x
        }
        if "mask_id" in x and "resolved_spans" in x:
            entry["resolved_rules"] = len(x["resolved_spans"].get("rules", []))
        if "embedding" in x:
            group = "members16" if "set_id" in x else "rules64lastallow"
            v = vector(x)
            if group == label:
                baselines[label] = v
            elif group in baselines:
                entry["l2_vs_" + group] = math.dist(v, baselines[group])
    result["tests"][label] = entry
    print(label, entry.get("error", {}).get("code", "ok"), flush=True)


def params(arguments):
    return {"model": MODEL, "encoding": "f32_base64", **arguments}


async def sdk(url):
    async with mcp_client(url) as (s, version):
        tools = {t.name: t.inputSchema for t in (await s.list_tools()).tools}
        result = {"version": version, "catalog_count": len(tools), "tests": {}}
        baselines = {}
        for label, name, args in cases(tools):
            answer = await s.call_tool(name, params(args))
            record(result, baselines, label, answer.model_dump(mode="json", by_alias=True))
        return result


def codex(mode, url):
    apps = mode == "apps"
    server = "codex_apps" if apps else "seq_qa"
    prefix = "embedding_mcp." if apps else ""
    config = [] if apps else ["-c", "mcp_servers.seq_qa.url=" + json.dumps(url)]
    with subprocess.Popen(
        ["codex", "app-server", "--stdio", *config],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ) as process:
        seq = 0

        def rpc(method, arguments, notify=False):
            nonlocal seq
            seq += 1
            req = {"method": method, "params": arguments}
            if not notify:
                req["id"] = seq
            print(json.dumps(req), file=process.stdin, flush=True)
            if notify:
                return
            for line in process.stdout:
                response = json.loads(line)
                if response.get("id") == seq:
                    if "error" in response:
                        raise ValueError(method, response["error"].get("code"))
                    return response["result"]
            raise RuntimeError("Codex app-server stopped")

        def timeout(*args):
            raise TimeoutError("Timed out testing Codex route")

        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(300)
        try:
            rpc(
                "initialize",
                {
                    "clientInfo": {"name": "embedding_catalog", "version": "1.0.0"},
                    "capabilities": {"experimentalApi": True},
                },
            )
            rpc("initialized", {}, True)
            if apps:
                rpc("app/list", {"limit": 100, "forceRefetch": True})
            tid = rpc("thread/start", {"cwd": os.getcwd(), "ephemeral": True})["thread"]["id"]
            page = rpc(
                "mcpServerStatus/list", {"threadId": tid, "serverName": server, "detail": "toolsAndAuthOnly"}
            )
            catalog = {
                name.removeprefix(prefix): v
                for s in page["data"]
                if s["name"] == server
                for name, v in s["tools"].items()
                if name.startswith(prefix)
            }
            tools = {k: v["inputSchema"] for k, v in catalog.items()}
            result = {"catalog_count": len(tools), "tools": sorted(tools), "tests": {}}
            if apps:
                app_id = catalog["embed"]["_meta"]["connector_id"]
                app = rpc("app/read", {"appIds": [app_id], "includeTools": True})
                for a in app.get("apps", []):
                    if a.get("id") == app_id:
                        result["app_read_count"] = len(a.get("toolSummaries", []))
            print("Available tools:", len(tools), flush=True)
            if "embed_set" not in tools:
                raise RuntimeError("No embed_set on route")
            result["input_schema"] = tools["embed_set"]["properties"]["inputs"]
            baselines = {}
            for label, name, args in cases(tools):
                try:
                    reply = rpc(
                        "mcpServer/tool/call",
                        {"threadId": tid, "server": server, "tool": prefix + name, "arguments": params(args)},
                    )
                except ValueError as exc:
                    result["tests"][label] = {"error": {"code": "client_rpc_error", "rpc_code": exc.args[-1]}}
                else:
                    record(result, baselines, label, reply)
            return result
        finally:
            signal.alarm(0)
            process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("sdk", "direct", "apps"))
    parser.add_argument("--url", default="http://127.0.0.1:18765/mcp", help="Only for sdk and direct")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = asyncio.run(sdk(args.url)) if args.mode == "sdk" else codex(args.mode, args.url)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
