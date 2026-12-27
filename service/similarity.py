"""Bounded, request-local cosine comparisons on the public float32 embeddings."""
import math

from contracts import (
    MAX_COMPARE_ITEMS, MODELS, Failure, check_dimensions, digest, encode_f32, experiment_items,
    is_openai_model, render_embedding,
)


def project(vector, dimension):
    """Keep leading coordinates. Return their pre-rescaling norm and unit vector."""
    leading = vector[:dimension]
    norm = math.hypot(*leading)
    if not math.isfinite(norm) or not norm:
        raise Failure("compute_error", f"Cannot normalize the first {dimension} dimensions (zero or nonfinite norm)")
    return norm, [v / norm for v in leading]


def truncate(result, dimension):
    """Truncate exactly the float32 vector a client would decode, before any JSON conversion."""
    full = render_embedding(result, "float")["embedding"]
    norm, unit = project(full, dimension)
    raw_norm = result.get("raw_norm")
    return {**result, "full_dimension": len(full), "dimension": dimension,
            "truncated_norm": norm,
            "truncated_raw_norm": None if raw_norm is None else raw_norm * (norm / math.hypot(*full)),
            "embedding": encode_f32(unit)}


def pair_stats(matrix, labels):
    """Micro averages over distinct unordered pairs. Empty populations are undefined."""
    within, between = [], []
    for i, row in enumerate(matrix):
        for j in range(i):
            (within if labels[i] == labels[j] else between).append(row[j])
    a = math.fsum(within) / len(within) if within else None
    b = math.fsum(between) / len(between) if between else None
    return {"within_mean": a, "between_mean": b, "within_pairs": len(within), "between_pairs": len(between),
            "separation": a - b if a is not None and b is not None else None}


def score_dimension(vectors, dimension, query_count, labels, return_vectors):
    # Use double precision for normalization and dot products. Float32 encoding
    # is only for the optional return path, as in a manual slice of a full row.
    unit = [project(vector, dimension)[1] for vector in vectors]
    symmetric = query_count is None
    rows = unit if symmetric else unit[:query_count]
    cols = unit if symmetric else unit[query_count:]
    matrix = []
    for i, a in enumerate(rows):
        row = []
        for j, b in enumerate(cols):
            if symmetric and j < i:
                score = matrix[j][i]
            elif a == b:
                score = 1.0
            else:
                score = min(1.0, max(-1.0, math.sumprod(a, b)))
            row.append(score)
        matrix.append(row)
    result = {"dimension": dimension, "similarity_matrix": matrix}
    if symmetric:
        if labels is not None:
            result["cluster_stats"] = pair_stats(matrix, labels)
    else:
        # Stable ties preserve document order. A runner-up may not exist.
        ranks = [sorted(range(len(row)), key=row.__getitem__, reverse=True) for row in matrix]
        result["rankings"] = ranks
        result["top1_margin"] = [row[r[0]] - row[r[1]] if len(r) >= 2 else None
                                 for r, row in zip(ranks, matrix, strict=True)]
    if return_vectors:
        encoded = [encode_f32(v) for v in unit]
        result["vectors"] = ({"texts": encoded} if symmetric else
                             {"queries": encoded[:query_count], "documents": encoded[query_count:]})
    return result


async def compare(scheduler, model, *, queries=None, documents=None, texts=None, labels=None,
                  output_dims=None, return_vectors=False, use_cache=True, **defaults):
    if texts is not None:
        if queries is not None or documents is not None:
            raise Failure("invalid_input", "Choose texts or queries and documents, never both")
        if labels is not None and len(labels) != len(texts):
            raise Failure("invalid_input", "labels must contain one label per text")
        groups = {"texts": texts}
    else:
        if not queries or not documents:
            raise Failure("invalid_input", "Provide texts, or both queries and documents")
        if labels is not None:
            raise Failure("invalid_input", "labels are only valid with texts")
        groups = {"queries": queries, "documents": documents}
    if sum(map(len, groups.values())) > MAX_COMPARE_ITEMS:
        raise Failure("invalid_input", f"At most {MAX_COMPARE_ITEMS} total inputs per comparison")
    full = MODELS[model]["dimension"]
    dims = check_dimensions(model, [full] if output_dims is None else output_dims)
    items = experiment_items(model, [entry for group in groups.values() for entry in group], use_cache=use_cache, **defaults)

    # Duplicates share a forward pass only if formatting boundaries, controls,
    # observations and all interventions agree. Retain their original indices.
    unique = {}
    keys = []
    for item in items:
        key = digest(item)
        unique.setdefault(key, item)
        keys.append(key)
    evaluated = await scheduler.interactive(model, list(unique.values()))
    lookup = dict(zip(unique, evaluated, strict=True))

    out = {"model": model, "mode": "symmetric" if texts is not None else "asymmetric",
           "full_dimension": full,
           "engine_version": "openai-api" if is_openai_model(model) else scheduler.worker.version,
           "inference_count": len(unique)}
    if is_openai_model(model):
        out["cache_hits"] = sum(1 for r in evaluated if r.get("cached") is True)
        out["api_inference_count"] = sum(1 for r in evaluated if "error" not in r and not r.get("cached"))
    vectors = []
    order = iter(keys)
    for role, group in groups.items():
        out[role] = []
        for index in range(len(group)):
            row = lookup[next(order)]
            if error := row.get("error"):
                raise Failure(error["code"], f"{role}[{index}]: {error['message']}", retryable=error["retryable"])
            vectors.append(render_embedding(row, "float")["embedding"])
            out[role].append({k: row[k] for k in ("raw_norm", "token_count", "formatted_text", "resolved_spans",
                                                  "attention_stats", "pooling", "mask_id", "rule_count", "pad_gemm_rows", "cached")
                              if row.get(k) is not None})
    if return_vectors:
        out["encoding"] = "f32_base64"
    query_count = None if texts is not None else len(queries)
    out["results"] = [score_dimension(vectors, dim, query_count, labels, return_vectors) for dim in dims]
    return out
