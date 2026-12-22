"""Contracts, bounds, offsets, pooling and durable pagination without a model."""
import base64
import math
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from contracts import (
    AttentionMask,
    Failure,
    digest,
    encode_f32,
    normalized_item,
    render_embedding,
)
from jsonschema import Draft202012Validator
from limits import check_arguments, protect_schema
from pydantic import ValidationError
from sequence_sets import (
    MODEL,
    Plan,
    SequenceSet,
    evaluate_sequence_set,
    regions,
    resolve,
    validate_job_size,
)
from storage import Storage


class Limits(unittest.TestCase):
    def test_schema_exact_limit_and_conditional(self):
        original = {"type": "object", "properties": {"inputs": {"type": "array", "maxItems": 256}}}
        tool = SimpleNamespace(name="embed_set", parameters=deepcopy(original))
        protect_schema(tool)
        Draft202012Validator.check_schema(tool.parameters)
        validator = Draft202012Validator(tool.parameters)
        for n, allow, valid in [(16, None, True), (17, False, False), (100, None, False),
                                (100, True, True), (256, True, True), (257, True, False)]:
            data = {"inputs": ["x"] * n}
            if allow is not None:
                data["allow_chunking"] = allow
            self.assertEqual(validator.is_valid(data), valid)
            if valid:
                check_arguments("embed_set", data)
            else:
                with self.assertRaises(Failure) as caught:
                    check_arguments("embed_set", data)
                self.assertEqual(caught.exception.info["count"], n)
                self.assertEqual(caught.exception.info["limit"], 256 if allow else 16)

    def test_rule_limits_at_all_depths(self):
        for n in (64, 65, 198):
            args = {"mask": {"rules": [{}] * n}}
            for tool, field in [("embed", ""), ("embed_batch", "inputs"), ("submit_embedding_job", "inputs"),
                                ("compare_texts", "queries"), ("embed_mask_sweep", "masks"),
                                ("start_mask_sweep_job", "masks")]:
                request = {field: [args]} if field else args
                if n <= 64:
                    check_arguments(tool, request)
                else:
                    with self.assertRaises(Failure) as caught:
                        check_arguments(tool, request)
                    error = caught.exception.info
                    self.assertEqual((error["code"], error["count"], error["limit"]), ("limit_exceeded", n, 64))
                    self.assertTrue(error["field"].endswith("mask.rules"))

    def test_counts_detect_missing_elements_without_changing_ids(self):
        for name, args in [
            ("embed_set", {"inputs": ["a"] * 16, "expected_input_count": 100}),
            ("embed", {"mask": {"rules": [{}] * 64, "expected_rule_count": 65}}),
            ("embed_sequence_set", {"sequences": [["x"]], "expected_sequence_count": 2}),
        ]:
            with self.assertRaises(Failure) as caught:
                check_arguments(name, args)
            self.assertEqual(caught.exception.info["code"], "count_mismatch")
        with self.assertRaises(ValidationError):
            AttentionMask(expected_rule_count=1)
        self.assertEqual(normalized_item(MODEL, "x", mask=AttentionMask(expected_rule_count=0)),
                         normalized_item(MODEL, "x"))


def make(rows, **kwargs):
    return Plan.make(SequenceSet(sequences=rows, **kwargs))


class Planning(unittest.TestCase):
    def test_sort_duplicates_and_whole_parent(self):
        rows = [["b", "m", "x"], ["a", "m", "x"], ["b", "m", "x"], ["b", "m", "z"], ["b", "z"]]
        for canonicalize in (True, False):
            p = make(rows, canonicalize=canonicalize, attention={"scope": "same_parent"})
            self.assertEqual(len(p.rows), 4)
            self.assertEqual([p.rows[i] for i in p.mapping], list(map(tuple, rows)))
            groups = [p.spec["groups"][i] for i in p.mapping]
            self.assertEqual([i for i, g in enumerate(groups) if g == groups[0]], [0, 2, 3])
            self.assertEqual(p.spec["ranks"], [sorted(p.rows).index(row) for row in p.rows])
        pref = make(rows, canonicalize=False, attention={"scope": "shared_prefix", "prefix_length": 1})
        self.assertEqual(pref.spec["groups"], [0, 1, 0, 0])

    def test_strict_inputs(self):
        for data in ([], [[]], [[""]], [["a", 1]], [["x"]] * 257):
            with self.assertRaises(ValidationError):
                make(data)
        for part in ("..", ".", "a/b", "\\", "\x00", " "):
            with self.assertRaises(Failure):
                make([[part]])
        for options in [{"serialization": "words"}, {"attention": {"scope": "shared_prefix"}},
                        {"attention": {"prefix_length": 2}}, {"attention": {"open_layers_0based": [1, 1]}},
                        {"probes": [{"sequence": 0, "component": 1}]}, {"expected_sequence_count": 2},
                        {"probes": [{"sequence": 0, "component": 0, "char_span": [0, 8]}]},
                        {"attention": {"scope": "shared_prefix", "prefix_length": 2}}]:
            with self.assertRaises(Failure):
                make([["a b"]], **options)
        with self.assertRaises(Failure) as caught:
            make([["文" * 11000]])
        self.assertEqual(caught.exception.info["field"], "text_bytes")

    def test_independent_components(self):
        p = make([["犬", "追う", "猫"], ["猫", "追う", "犬"]], serialization="words",
                 include_independent_components=True, canonicalize=False, attention={"open_layers_0based": [0, 23]})
        self.assertEqual(p.spec["texts"][:2], ["犬 追う 猫", "猫 追う 犬"])
        self.assertEqual(p.spec["groups"], [0, 0, 1, 2, 3])
        self.assertEqual(p.components, sorted({"犬", "追う", "猫"}))

    def test_overlapping_pieces_and_duplicate_probe(self):
        plan = make([["東", "京"]] * 2, probes=[{"sequence": 1, "component": 0, "layers_0based": [3]}],
                    return_component_vectors="all")
        # A synthetic single tokenizer piece covers both components and their separators.
        layout = {"token_count": 3, "offsets": [0, 3], "token_ids": [1, 13, 2], "layout_id": "id",
                  "max_tokens": 2048, "piece_bytes": [base64.b64encode(x.encode()) for x in ("B", "/東/京", "E")]}
        result = plan.metadata(layout)
        rows = resolve(plan, layout, result, True)
        self.assertEqual(rows, [[[1, 2], [1, 2]]])
        self.assertEqual(result["probes"][0]["sequence_index"], 0)
        self.assertEqual(result["sequence_ids"], [digest(["東", "京"])])
        requested = regions(plan, result, rows)
        self.assertEqual(len(requested), 3)
        self.assertEqual([row["layer"] for row in requested], [-1, -1, 3])

    def test_job_bounds(self):
        spec = SequenceSet(sequences=[["a", str(i)] for i in range(256)], return_sequence_vectors=True)
        validate_job_size([spec] * 15)
        with self.assertRaises(Failure) as caught:
            validate_job_size([spec] * 16)
        self.assertEqual(caught.exception.info["field"], "job_regions")

    def test_page_bound_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.db"
            db = Storage(path, 900)
            rows = [{"sequence_set": {"sequences": [["a"]]}}] * 3
            identity = {"model": MODEL}
            job = db.submit("page", MODEL, identity, rows, "float")["job_id"]
            row = {"sequence_count": 1, "encoding": "f32_base64",
                   "sequence_vectors": [{"dimension": 2, "embedding": encode_f32([0.0, 1.0])}]}
            db.pick()
            db.finish_item(job, 0, row)
            db.close()
            db = Storage(path, 900)
            self.addCleanup(db.close)
            self.assertTrue(db.submit("page", MODEL, identity, rows, "float")["replayed"])
            self.assertEqual(db.pick()["idx"], 1)
            db.finish_item(job, 1, {"error": {"code": "invalid_input"}})
            db.finish_item(job, 2, row)
            with patch("storage.PAGE_BYTES", 10):
                page = db.page(job, None, 3)
                self.assertEqual(len(page["items"]), 1)
                self.assertEqual(page["items"][0]["sequence_vectors"][0]["embedding"], [0, 1])
                cursor = page["next_cursor"]
                self.assertEqual(db.page(job, cursor, 3)["items"][0]["index"], 1)


class Execution(unittest.IsolatedAsyncioTestCase):
    async def test_too_long_does_not_infer(self):
        async def fake(body, inspect):
            self.assertTrue(inspect)
            return {"token_count": 2049, "max_tokens": 2048}

        with self.assertRaises(Failure) as err:
            await evaluate_sequence_set({"sequences": [["x"]]}, {"model": MODEL, "projector_sha256": None},
                                        "test", fake, False)
        self.assertEqual(err.exception.info["count"], 2049)

    async def test_equal_weight_not_length_weight(self):
        calls = []

        async def fake(body, inspect):
            calls.append(inspect)
            if inspect:
                return {"token_count": 7, "offsets": [0, 3, 7], "token_ids": list(range(7)), "layout_id": "id",
                        "max_tokens": 2048, "piece_bytes": [base64.b64encode(x.encode())
                                                          for x in ("B", "/a", "E", "B", "/", "b", "E")]}
            self.assertEqual(body["pool_span"], {"start": 0, "end": 7})
            vectors = [[3.0, 0], [0, 8.0]]
            return {"token_count": 7, "layout_id": "id", "engine_version": "v",
                    "layer_probes": [{"layer": -1, "raw_norm": math.hypot(*v), "dimension": 768,
                                      "encoding": "f32_base64", "vector": encode_f32(v + [0] * 766)} for v in vectors],
                    "embedding": [0.6, 0.8] + [0] * 766, "raw_norm": 5.0}

        params = {"sequences": [["a"], ["a"], ["b"]], "pooling": ["unit_sequence_mean", "token_mean"]}
        value = await evaluate_sequence_set(params, {"model": MODEL, "projector_sha256": None, "engine_version": "v"},
                                            "test", fake, False)
        self.assertEqual(calls, [True, False])
        self.assertNotIn("sequence_vectors", value)
        result = render_embedding(value, "float")
        self.assertAlmostEqual(result["pooling"]["unit_sequence_mean"]["embedding"][0], math.sqrt(.5))
        self.assertAlmostEqual(result["pooling"]["token_mean"]["embedding"][0], .6)
