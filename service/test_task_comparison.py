"""Task templates, unambiguous token boundaries and one-pass cosine comparisons."""
import base64
import math
import struct
import unittest
from unittest.mock import AsyncMock, MagicMock

from pydantic import TypeAdapter, ValidationError

from contracts import (
    AttentionMask, ComparisonItem, Failure, LABELS, MODELS, OUTPUT_DIMS, TaskText, check_dimensions,
    encode_f32, experiment_items, normalized_item, render_embedding,
)
from similarity import compare, project, score_dimension, truncate
from spans import RequestSpans
from test_mechanisms import layout
from text_tasks import TASKS, format_text, task_capabilities


class Templates(unittest.TestCase):
    def test_real_formatted_text_and_title_offsets(self):
        title = "桜{text} | text: 桜"
        req = TaskText(text=title, task="document", title=title)
        prepared = normalized_item("embeddinggemma2", req)
        formatted = prepared["parts"][0]["text"]
        self.assertEqual(formatted, f"title: {title} | text: {title}")
        a, b = prepared["sections"]["title"]
        self.assertEqual((a, formatted[a:b]), (7, title))
        self.assertEqual(formatted[prepared["sections"]["body_start"]:], title)
        for empty in (None, ""):
            t, chars = format_text("embeddinggemma2", "apple", "document", empty)
            self.assertEqual(t, "title: none | text: apple")
            self.assertIsNone(chars["title"])
        for invalid in ({"title": "absent"}, {"task": "question"}, {"task": "document", "title": 0}):
            with self.assertRaises(ValidationError):
                TaskText(text="z", **invalid)

    def test_model_metadata_matches_formatter(self):
        for model in MODELS:
            with self.subTest(model=model):
                spec = task_capabilities(model)
                self.assertEqual(set(spec["task_presets"]), set(TASKS))
                self.assertEqual(spec["task_presets"]["none"], "{text}")
                self.assertEqual(normalized_item(model, TaskText(text=" X ")), normalized_item(model, " X "))
                for task, template in spec["task_presets"].items():
                    self.assertEqual(format_text(model, "猫", task)[0], template.format(text="猫"))
                self.assertEqual(format_text(model, "猫", "document", "犬")[0],
                                 spec["document_with_title"].format(title="犬", text="猫"))
        self.assertEqual(format_text("e5", "猫", "document")[0], "passage: 猫")
        self.assertEqual(format_text("e5", "猫", "classification")[0], "query: 猫")
        self.assertEqual(format_text("minilm", "猫", "search_query")[0], "猫")
        self.assertEqual(format_text("qwen3", "猫", "search_query")[0],
                         "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:猫")

    def test_dimensions_and_types(self):
        for model, spec in MODELS.items():
            width = spec["dimension"]
            self.assertEqual(check_dimensions(model, [1, width]), [1, width])
            for dims in ([width+1], [1, 1], [False], [1.0], [0], []):
                with self.assertRaises(Failure):
                    check_dimensions(model, dims)
        for dims in ([1.5], ["32"], [False], list(range(1, 18)), [], [0]):
            with self.assertRaises(ValidationError):
                TypeAdapter(OUTPUT_DIMS).validate_python(dims)
        with self.assertRaises(ValidationError):
            TypeAdapter(LABELS).validate_python([True])
        with self.assertRaises(Failure):
            experiment_items("minilm", ["x"], output_dim=385)

    def test_no_ambiguous_aliases(self):
        for options in ({"query_heads": [1]}, {"key": {"start": 0, "end": 1}},
                        {"key": {"name": "prefix", "invert": 1}}):
            with self.assertRaises(ValidationError):
                AttentionMask(rules=[{"query": "body", "key": "prefix", "action": "block", **options}])
        with self.assertRaises(ValidationError):
            ComparisonItem(input="x", attention_stats={"span_pairs": []})

    def test_per_item_overrides(self):
        items = experiment_items("e5", [
            "a", ComparisonItem(input="b", mask=None, attention_stats=False, pool_span=None),
            ComparisonItem(input="c", mask={"preset": "self_only"}, pooling_override="last"),
        ], mask=AttentionMask(preset="causal"), attention_stats=True, pool_span="body", pooling_override="first")
        a, b, c = items
        self.assertEqual((a["mask"]["preset"], a["pool_span"]), ("causal", {"name": "body"}))
        self.assertIsNone(b["mask"])
        self.assertNotIn("attention_stats", b)
        self.assertNotIn("pool_span", b)
        self.assertEqual((c["mask"]["preset"], c["pooling_override"]), ("self_only", "last"))


class Spans(unittest.IsolatedAsyncioTestCase):
    async def test_repeated_title_body_split_utf8_and_invert(self):
        title = "桜"
        item = TaskText(text=title, task="document", title=title)
        first, second = title.encode()[:2], title.encode()[2:]
        tokens = [b"title:", b" "+first, second, b" | text:", b" "+first, second]
        get = AsyncMock(return_value=layout(tokens))
        scope = RequestSpans()
        entry = ComparisonItem(input=item, mask={"rules": [{"action": "block", "query": "body",
                                                           "key": {"name": "body", "invert": True}}]},
                               pool_span="body", reset_span_positions="title",
                               span_pairs=[{"name": "m", "query_span": "body", "key_span": "title"}])
        req, = experiment_items("embeddinggemma2", [entry])
        sections = req.pop("sections")
        req.update(req.pop("mask"))
        req.pop("layout_id")
        result = await scope.resolve(req, get, sections)
        self.assertEqual((result["prefix"], result["title"], result["body"]), ([1, 5], [2, 4], [5, 7]))
        self.assertEqual(result["rules"][0]["key"], [[0, 5], [7, 8]])
        self.assertEqual(result["span_pairs"][0]["key_span"], [2, 4])
        self.assertEqual(result["pool_span"], [5, 7])
        self.assertEqual(req["position_ids"], [0, 1, 0, 1, 4, 5, 6, 7])
        # Same bytes as the previous row, but supplied as raw text. Do not leak role metadata.
        raw = {"parts": req["parts"], "pool_span": {"name": "body"}}
        result = await scope.resolve(raw, get)
        self.assertIsNone(result["prefix"])
        self.assertIsNone(result["title"])
        self.assertEqual(result["body"], [1, 7])
        get.assert_awaited_once()

    async def test_unknown_tokens_require_verified_partitions(self):
        scope = RequestSpans()
        full = layout([b" ", b"<unk>", b" ", b"<unk>"])
        sections = {"body_start": 2, "title": [0, 1]}
        parts = [{"text": "𠮷\n𠮷"}]
        get = AsyncMock(return_value=layout([b" ", b"<unk>"]))
        expected = {"prefix": [1, 4], "body": [4, 5], "title": [2, 3]}
        for _ in range(2):
            self.assertEqual(await scope.named(full, sections, parts, get), expected)
        self.assertEqual(get.await_count, 2)
        with self.assertRaisesRegex(Failure, "Cannot align"):
            await RequestSpans().named(full, sections, parts, AsyncMock(return_value=layout([b"wrong"])))

    async def test_missing_title_or_prefix(self):
        for name in ("title", "prefix"):
            with self.assertRaisesRegex(Failure, name):
                await RequestSpans().resolve({"parts": [{"text": "x"}], "pool_span": name},
                                             AsyncMock(return_value=layout([b"x"])))


class Comparison(unittest.IsolatedAsyncioTestCase):
    def test_projection_and_norms(self):
        full = {"dimension": 3, "raw_norm": 13.0, "embedding": encode_f32([3/13, 4/13, 12/13])}
        part = truncate(full, 2)
        self.assertEqual(part["full_dimension"], 3)
        self.assertEqual(part["dimension"], 2)
        self.assertAlmostEqual(part["truncated_norm"], 5/13)
        self.assertAlmostEqual(part["truncated_raw_norm"], 5, places=6)
        x, y = render_embedding(part, "float")["embedding"]
        self.assertAlmostEqual(x, 0.6)
        self.assertAlmostEqual(y, 0.8)
        self.assertEqual(part["raw_norm"], full["raw_norm"])
        self.assertAlmostEqual(math.hypot(x, y), 1.0)
        with self.assertRaisesRegex(Failure, "zero"):
            project([0, 1], 1)

    def test_margins_ties_and_unordered_pairs(self):
        vs = [[1, 0], [-1, 0], [1, 0], [0, 1], [1, 0]]
        result = score_dimension(vs, 2, 2, None, False)
        self.assertEqual(result["rankings"], [[0, 2, 1], [1, 0, 2]])
        self.assertEqual(result["top1_margin"], [0, 1])
        self.assertEqual(score_dimension(vs[:2], 2, 1, None, False)["top1_margin"], [None])
        stats = score_dimension(vs[:4], 2, None, ["a", "b", "a", "b"], False)["cluster_stats"]
        self.assertEqual(stats, {"within_pairs": 2, "between_pairs": 4,
                                 "within_mean": 0.5, "between_mean": -0.5, "separation": 1.0})
        for group in (["a"]*4, list(range(4))):
            stats = score_dimension(vs[:4], 2, None, group, False)["cluster_stats"]
            self.assertIsNone(stats["separation"])

    async def test_only_one_full_pass_per_distinct_item(self):
        scheduler = MagicMock()
        scheduler.worker.version = "test"
        scheduler.interactive = AsyncMock(return_value=[
            {"dimension": 768, "raw_norm": 3.0, "token_count": 1, "formatted_text": name, "resolved_spans": {},
             "embedding": encode_f32([1.0] + [x] * 767)} for x, name in enumerate(("x", "y"))])
        dims = [128, 768, 256, 512]
        args = dict(texts=["x", "x", "y"], output_dims=dims, labels=["a", "a", "b"])
        resp = await compare(scheduler, "embeddinggemma2", **args)
        scheduler.interactive.assert_awaited_once()
        items = scheduler.interactive.call_args.args[1]
        self.assertEqual(len(items), 2)
        self.assertFalse(any("output_dim" in row for row in items))
        self.assertEqual([r["dimension"] for r in resp["results"]], dims)
        for result in resp["results"]:
            self.assertNotIn("vectors", result)
            self.assertEqual(result["similarity_matrix"][1][0], 1.0)
            self.assertAlmostEqual(result["cluster_stats"]["between_mean"], 1/math.sqrt(result["dimension"]))
        vectors = await compare(scheduler, "embeddinggemma2", **args, return_vectors=True)
        for result in vectors["results"]:
            size = result["dimension"]
            vector = struct.unpack(f"<{size}f", base64.b64decode(result["vectors"]["texts"][2]))
            self.assertAlmostEqual(math.hypot(*vector), 1)

    async def test_errors_do_not_silently_remove_rows(self):
        scheduler = MagicMock()
        scheduler.interactive = AsyncMock()
        for bad in ({}, {"texts": ["a"], "queries": ["b"]}, {"documents": ["b"]},
                    {"queries": ["a"], "documents": ["b"], "labels": [1]},
                    {"texts": ["a", "b"], "labels": [1]}, {"texts": ["x"], "output_dims": [769]},
                    {"queries": ["a"], "documents": ["b"]*32}):
            with self.assertRaises(Failure):
                await compare(scheduler, "embeddinggemma2", **bad)
        scheduler.interactive.assert_not_awaited()
        scheduler.interactive.return_value = [{"error": Failure("invalid_input", "absent").info}]
        with self.assertRaisesRegex(Failure, r"texts\[0\].*absent"):
            await compare(scheduler, "e5", texts=["a"])


if __name__ == "__main__":
    unittest.main()
