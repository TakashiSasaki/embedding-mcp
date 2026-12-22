"""Check MRL projections and scores on all four CPU models, using one input set."""
import argparse
import asyncio
import base64
import math
from pathlib import Path
import struct

from measure import call, examples, mcp_client, save


def normalized(values, dimension):
    prefix = values[:dimension]
    length = math.sqrt(math.fsum(x * x for x in prefix))
    return [x / length for x in prefix]


def product(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


async def check(url, out):
    case = examples()[0]
    texts = case["queries"] + case["documents"]
    results = {}
    async with mcp_client(url) as (s, version):
        models = (await call(s, "list_models"))["models"]
        assert len(models) == 4
        for model in models:
            name = model["id"]
            dim = model["dimension"]
            dims = model["text_experiments"]["recommended_mrl_dims"] or [dim, 256, 128]
            dims = [*dims, 1]
            batch = await call(s, "embed_batch", model=name, inputs=texts, pool_span="body")
            original = [item["embedding"] for item in batch["items"]]
            data = await call(s, "compare_texts", model=name, queries=texts[:1], documents=texts[1:],
                              pool_span="body", output_dims=dims, return_vectors=True)
            assert data["full_dimension"] == dim and data["inference_count"] == 3
            assert [x["dimension"] for x in data["results"]] == dims
            errors, vector_errors = [], []
            for row in data["results"]:
                width = row["dimension"]
                vectors = [normalized(full, width) for full in original]
                encoded = row["vectors"]["queries"] + row["vectors"]["documents"]
                for expected, packed in zip(vectors, encoded, strict=True):
                    actual = struct.unpack(f"<{width}f", base64.b64decode(packed, validate=True))
                    vector_errors.extend(abs(a-b) for a, b in zip(actual, expected, strict=True))
                scores = [product(vectors[0], other) for other in vectors[1:]]
                errors.extend(abs(a-b) for a, b in zip(scores, row["similarity_matrix"][0], strict=True))
                errors.append(abs(abs(scores[0]-scores[1]) - row["top1_margin"][0]))
                assert row["rankings"][0] == sorted(range(2), key=scores.__getitem__, reverse=True)
            assert max(errors) < 1e-14 and max(vector_errors) < 3e-8
            results[name] = {"tested_dims": dims, "model_sha256": model["model_sha256"],
                             "mrl_supported": model["text_experiments"]["mrl_supported"],
                             "max_score_or_margin_error": max(errors), "max_vector_error": max(vector_errors),
                             "inference_count": data["inference_count"]}
            print(name, dims, max(errors), max(vector_errors), flush=True)
    save(out, {"service_version": version, "inputs": texts, "pool_span": "body", "models": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18765/mcp")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(check(args.url, args.out))
