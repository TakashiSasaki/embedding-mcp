"""Reject oversized arrays at MCP ingress, before SDK coercion and scheduling."""

import copy

from contracts import (
    MAX_ASYNC_SWEEP,
    MAX_BATCH,
    MAX_COMPARE_ITEMS,
    MAX_DETOKENIZE_IDS,
    MAX_JOB,
    MAX_RULES,
    MAX_SET_INPUTS,
    MAX_SWEEP,
    MAX_TOKENIZER_COMPARE,
    MAX_TOKENIZER_TEXTS,
    MAX_VOCAB_ITEMS,
    check_count,
)
from sequence_sets import MAX_PROBES, MAX_SEQUENCES


def bounded_arrays(schema):
    """Express the same bound without a maxItems hint that some clients use to slice input."""
    if isinstance(schema, list):
        for item in schema:
            bounded_arrays(item)
    elif isinstance(schema, dict):
        if "maxItems" in schema and schema.get("type") == "array":
            limit = schema.pop("maxItems")
            schema["not"] = {"type": "array", "minItems": limit + 1}
            schema["description"] = (schema.get("description", "") + f" At most {limit} entries. Never truncate.").strip()
        for value in schema.values():
            bounded_arrays(value)


def inline_schema_refs(schema):
    """Inline local $defs references so clients see nested object properties directly."""
    defs = schema.get("$defs")
    if not isinstance(defs, dict):
        return

    def resolve(node, seen=()):
        if isinstance(node, list):
            return [resolve(item, seen) for item in node]
        if not isinstance(node, dict):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            name = ref[len("#/$defs/"):]
            if name in defs and name not in seen:
                resolved = resolve(copy.deepcopy(defs[name]), seen + (name,))
                extra = {k: resolve(v, seen) for k, v in node.items() if k != "$ref"}
                if isinstance(resolved, dict) and extra:
                    resolved = {**resolved, **extra}
                return resolved
        return {k: resolve(v, seen) for k, v in node.items()}

    inlined = {k: resolve(v) for k, v in schema.items() if k != "$defs"}
    schema.clear()
    schema.update(inlined)


def protect_schema(tool):
    inline_schema_refs(tool.parameters)
    bounded_arrays(tool.parameters)
    if tool.name == "embed_set":
        tool.parameters.update({
            "if": {"properties": {"allow_chunking": {"const": True}}, "required": ["allow_chunking"]},
            "else": {"properties": {"inputs": {"not": {"type": "array", "minItems": MAX_BATCH + 1}}}},
        })


def check_arguments(name, args):
    # A cached client may still slice using the previous 16/64 limits.
    # Warn even on a successful call if no independent count was supplied.
    notices = set()

    def mask(item, path):
        mask = item.get("mask") if isinstance(item, dict) else None
        if isinstance(mask, dict) and isinstance(rules := mask.get("rules", []), list):
            check_count(path + "mask.rules", len(rules), MAX_RULES, mask.get("expected_rule_count"))
            if len(rules) == MAX_RULES and mask.get("expected_rule_count") is None:
                notices.add("Received 64 mask rules. Verify the original length or pass mask.expected_rule_count to detect truncation.")

    def sequences(item, path):
        if isinstance(item, dict) and isinstance(item.get("sequences"), list):
            check_count(path + "sequences", len(item["sequences"]), MAX_SEQUENCES, item.get("expected_sequence_count"))
            if isinstance(item.get("probes"), list):
                check_count(path + "probes", len(item["probes"]), MAX_PROBES)

    mask(args, "")
    sequences(args, "")
    fields = {
        "embed_set": {"inputs": MAX_SET_INPUTS if args.get("allow_chunking") is True else MAX_BATCH},
        "embed_batch": {"inputs": MAX_BATCH},
        "embed_mask_sweep": {"masks": MAX_SWEEP},
        "start_mask_sweep_job": {"masks": MAX_ASYNC_SWEEP},
        "submit_embedding_job": {"inputs": MAX_JOB},
        "compare_texts": dict.fromkeys(("queries", "documents", "texts"), MAX_COMPARE_ITEMS),
        "compare_tokenizers": {"tokenizers": MAX_TOKENIZER_COMPARE, "texts": MAX_TOKENIZER_TEXTS},
        "detokenize": {"token_ids": MAX_DETOKENIZE_IDS},
        "inspect_vocab": {"token_ids": MAX_VOCAB_ITEMS, "tokens": MAX_VOCAB_ITEMS},
    }
    for field, limit in fields.get(name, {}).items():
        values = args.get(field)
        if isinstance(values, list):
            expected = None
            if name == "embed_set":
                expected = args.get("expected_input_count")
            elif name == "compare_tokenizers" and field == "texts":
                expected = args.get("expected_text_count")
            elif name == "compare_tokenizers" and field == "tokenizers":
                expected = args.get("expected_tokenizer_count")
            check_count(field, len(values), limit, expected)
            if name == "embed_set" and len(values) in (MAX_BATCH, MAX_SET_INPUTS) and args.get("expected_input_count") is None:
                notices.add(f"Received {len(values)} inputs. Verify the original length or pass expected_input_count to detect truncation.")
            for i, item in enumerate(values):
                mask(item, f"{field}[{i}].")
                sequences(item, f"{field}[{i}].")
    return sorted(notices)
