"""Run the sequence examples against a live MCP endpoint and save compact, repeatable evidence."""
import argparse
import asyncio
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from contracts import digest
from sequence_checks import MODEL, vector
from verify import call, mcp_client


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n")


def examples():
    guide = (ROOT / "service/README.md").read_text()
    section = guide.split("### 順序のある列を集合として扱う\n", 1)[1].split("### マスクの例", 1)[0]
    examples = [json.loads(raw) for raw in re.findall(r"```json\n(.*?)\n```", section, re.DOTALL)]
    assert len(examples) == 2
    return examples


def summarize(row):
    return {"dimension": row["dimension"], "raw_norm": row["raw_norm"], "sha256_json": digest(row),
            "norm": math.hypot(*vector(row))}


async def measure(url, dest):
    dest.mkdir(parents=True, exist_ok=True)
    async with mcp_client(url) as (s, version):
        tools = (await s.list_tools()).tools
        schemas = [t.model_dump(mode="json", by_alias=True, exclude_none=True) for t in tools]
        assert len(schemas) == 17
        features = await call(s, "list_models")
        status = await call(s, "runtime_status")
        usage = {"version": version, "engine_version": status["engine_version"], "engine_id": status["engine_id"]}
        for key, args in zip(("paths", "words"), examples(), strict=True):
            layout = await call(s, "inspect_sequence_set", **args)
            answer = await s.call_tool("embed_sequence_set", args)
            assert not answer.isError
            r = answer.structuredContent
            assert r["layout_id"] == layout["layout_id"] and layout["inference_count"] == 0 and r["inference_count"] == 1
            summary = {k: r[k] for k in ("sequence_ids", "set_id", "layout_id", "input_to_sequence", "mask_id",
                                         "unit_spans", "attention", "token_count", "sequence_token_count", "inference_count")}
            summary.update(positions=layout["position_ids"], token_ids=layout["token_ids"], units=layout["units"],
                           pools={name: summarize(v) for name, v in r["pooling"].items()},
                           result_sha256_json=digest(r), request=args, mcp_text_bytes=len(answer.content[0].text.encode()))
            if key == "paths":
                probe = r["probes"][0]
                summary.update(projected=summarize(probe["projected"]), probe_span=probe["span"],
                               block_outputs=[{"layer": b["layer"], **summarize(b)} for b in probe["block_outputs"]])
            else:
                summary.update(independent_names=r["independent_names"], component_to_independent=r["component_to_independent"])
            usage[key] = summary
        independent = await call(s, "embed_set", model=MODEL, inputs=["甲", "乙"] * 8 + ["丙"],
                                 allow_chunking=True, expected_input_count=17, encoding="f32_base64")
        assert independent["input_count"] == 17 and independent["member_count"] == 3
        usage["independent"] = {k: v for k, v in independent.items() if k != "embedding"}
        failures = {}
        for n in (17, 100):
            response = await s.call_tool("embed_set", {"model": MODEL, "inputs": [str(i) for i in range(n)]})
            assert response.isError and response.structuredContent["error"]["count"] == n
            failures[str(n)] = response.structuredContent["error"]
        for n in (65, 198):
            rule = {"action": "block", "query": "body", "key": {"special": "bos"}}
            response = await s.call_tool("embed", {"model": MODEL, "input": "ready", "mask": {"rules": [rule] * n}})
            assert response.isError and response.structuredContent["error"]["count"] == n
            failures[str(n)] = response.structuredContent["error"]
        usage["excess"] = failures
        sample = await call(s, "compare_texts", model=MODEL, texts=["test", "test"], output_dims=[768, 128])
        assert sample["inference_count"] == 1 and sample["results"][1]["similarity_matrix"][0] == [1.0, 1.0]
        usage["compare_smoke"] = digest(sample)
        save(dest / "schemas.json", schemas)
        save(dest / "features.json", features)
        save(dest / "usage.json", usage)
        print(version, len(schemas), "tools", digest(usage), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18765/mcp")
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    asyncio.run(measure(options.url, options.out))
