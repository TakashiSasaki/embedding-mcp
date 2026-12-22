"""Run the comparison examples and a task sensitivity check on an MCP endpoint."""
import argparse
import asyncio
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from verify import call, mcp_client  # noqa: E402


def examples():
    guide = (ROOT / "service/README.md").read_text(encoding="utf8")
    blocks = re.findall(r"\x60{3}json\n(.*?)\n\x60{3}", guide, re.S)
    return [json.loads(block) for block in blocks]


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


async def measure(url, dest):
    async with mcp_client(url) as (session, version):
        tools = [tool.model_dump(mode="json", exclude_none=True, by_alias=True)
                 for tool in (await session.list_tools()).tools]
        models = (await call(session, "list_models"))["models"]
        features = {m["id"]: m["text_experiments"] for m in models}
        assert all(m["weights_present"] for m in models)
        assert set(features) == {"e5", "minilm", "qwen3", "embeddinggemma2"}
        assert all(f["compare_texts"] and len(f["task_presets"]) == 9 for f in features.values())
        assert features["embeddinggemma2"]["recommended_mrl_dims"] == [768, 512, 256, 128]
        status = await call(session, "runtime_status")
        usage = {"service_version": version, "engine_version": status["engine_version"],
                 "engine_id": status["engine_id"], "threads": status["threads"]}
        print(version, status["engine_version"], len(tools), "tools", flush=True)
        search, cluster, ablation = examples()[:3]
        # Keep the body and the two documents fixed. Apply even out-of-domain
        # instructions here to observe sensitivity, not to estimate task accuracy.
        tasks = ("none", "search_query", "question_answering", "fact_checking", "code_retrieval",
                 "classification", "clustering", "sentence_similarity")
        queries = [{"text": search["queries"][0]["text"], "task": task} for task in tasks]
        variants = {**search, "queries": queries}
        for case, request, count in (("search", search, 3), ("cluster", cluster, 4),
                                     ("ablation", ablation, 2), ("prefixes", variants, 10)):
            response = await session.call_tool("compare_texts", request)
            if response.isError:
                raise ValueError(response.content[0].text)
            data = response.structuredContent
            text = response.content[0].text
            assert json.loads(text) == data and data["engine_version"] == usage["engine_version"]
            assert data["inference_count"] == count and "encoding" not in data
            assert [r["dimension"] for r in data["results"]] == request.get("output_dims", [768])
            assert all("vectors" not in r for r in data["results"])
            usage[case] = {"request": request, "response": data, "mcp_text_bytes": len(text.encode("utf8"))}
            print(case, count, "inferences,", usage[case]["mcp_text_bytes"], "text bytes", flush=True)
        for row in usage["search"]["response"]["results"]:
            scores, = row["similarity_matrix"]
            assert row["rankings"] == [[0, 1]] and row["top1_margin"] == [scores[0] - scores[1]]
        for row, single in zip(usage["prefixes"]["response"]["results"],
                               usage["search"]["response"]["results"], strict=True):
            assert row["similarity_matrix"][1] == single["similarity_matrix"][0]
            for scores, ranks, margin in zip(row["similarity_matrix"], row["rankings"], row["top1_margin"], strict=True):
                assert len(scores) == 2 and len(ranks) == 2 and ranks[0] != ranks[1]
                assert scores[ranks[0]] - scores[ranks[1]] == margin >= 0
        for row in usage["cluster"]["response"]["results"]:
            stats = row["cluster_stats"]
            assert (stats["within_pairs"], stats["between_pairs"]) == (2, 4)
            assert stats["within_mean"] - stats["between_mean"] == stats["separation"]
        normal, blocked = usage["ablation"]["response"]["texts"]
        assert 0 < normal["attention_stats"]["mean_all"]["body_to_title"] < 1
        assert all(r["body_to_title"] == 0 for r in blocked["attention_stats"].values())
        assert blocked["resolved_spans"]["rules"] == [{"index": 0, "query": [9, 19], "key": [1, 9]}]
        dest.mkdir(parents=True, exist_ok=True)
        for name, payload in (("features", features), ("schemas", tools), ("usage", usage)):
            save(dest / (name + ".json"), payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18765/mcp")
    parser.add_argument("--out", type=Path, required=True, help="Directory for the three JSON files")
    args = parser.parse_args()
    asyncio.run(measure(args.url, args.out))
