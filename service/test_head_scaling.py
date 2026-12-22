"""Contract, selector and compact job tests. No models or service required."""
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic import ValidationError

from contracts import (AttentionMask, EmbeddingItem, ExperimentItem, Failure, encode_f32, experiment_items,
                       mask_id, normalized_item)
from runtime import Scheduler, aggregate_masses
from spans import RequestSpans, complement
from sweeps import Sweep, SweepJob, SweepJobs
from test_mechanisms import layout


ALL = {"kind": "all"}
BLOCK = {"query": ALL, "action": "block"}
PAIR = {"name": "p", "query_span": [0, 1], "key_span": [0, 1]}


def prepared(**kwargs):
    return normalized_item("e5", EmbeddingItem(input="abc", mask=AttentionMask(**kwargs)))


class Contracts(unittest.TestCase):
    def test_mask_hashes(self):
        old = prepared(preset="causal")["mask"]
        self.assertEqual(old, {"preset": "causal", "layers": "all", "heads": "all", "layout_id": None, "rules": []})
        self.assertIsNone(prepared(allow_empty_row=False, head_scales=[])["mask"])
        rule = {**BLOCK, "key": ALL}
        self.assertEqual(prepared(rules=[rule]), prepared(rules=[
            {**rule, "diagonal": False, "query": {**ALL, "invert": False}}]))
        scope = {"layers": [9, 2, 2], "heads": [3, 1, 3], "scale": 0}
        scale = prepared(head_scales=[scope])["mask"]
        self.assertEqual(scale["head_scales"], [{"layers": [2, 9], "heads": [1, 3], "scale": 0.0}])
        variants = [old, scale, {**scale, "allow_empty_row": True}, prepared(rules=[rule])["mask"],
                    prepared(rules=[{**BLOCK, "diagonal": True}])["mask"]]
        self.assertEqual(len({mask_id("id", m) for m in variants}), len(variants))

    def test_reject_malformed_operations(self):
        for bad in (True, "0", None, float("nan"), float("-inf"), 1e39):
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                AttentionMask(head_scales=[{"scale": bad}])
        for kwargs in ({"rules": [BLOCK]}, {"rules": [{**BLOCK, "key": {"special": "cls"}}]},
                       {"head_scales": [{"scale": 2, "query_heads": [1]}]},
                       {"head_scales": [{"scale": 2}] * 129}, {"allow_empty_row": 1},
                       {"rules": [{**BLOCK, "key": {**ALL, "invert": 1}}]}):
            with self.subTest(kwargs=str(kwargs)[:80]), self.assertRaises(ValidationError):
                AttentionMask(**kwargs)

    def test_prepare_guards(self):
        scheduler = MagicMock(spec=Scheduler)
        scheduler.worker = MagicMock()
        scheduler.worker.identity.return_value = dict.fromkeys(("model", "model_sha256", "upstream_commit", "projector_sha256", "media_tools"))
        for item in (prepared(head_scales=[{"layers": [24], "scale": 0}]),
                     prepared(head_scales=[{"heads": [4], "scale": 1}]),
                     prepared(rules=[{**BLOCK, "key": {"kind": "range", "start": 0, "end": 1, "invert": True}}])):
            with self.assertRaises(Failure):
                Scheduler.prepare(scheduler, "embeddinggemma2", item)
        with self.assertRaises(Failure):
            Scheduler.prepare(scheduler, "qwen3", {**prepared(), "pad_gemm_rows": True})
        scheduler.storage = MagicMock()
        scheduler.storage.get_media.return_value = {"size": 1, "mime": "image/png", "data": b"a"}
        for item in (prepared(head_scales=[{"scale": 0}]), prepared(allow_empty_row=True),
                     prepared(rules=[{**BLOCK, "diagonal": True}]), prepared(rules=[{**BLOCK, "key": {"special": "bos"}}]),
                     {**prepared(), "pad_gemm_rows": True}):
            item["parts"].append({"type": "image", "media_id": "test"})
            with self.assertRaises(Failure) as err:
                Scheduler.prepare(scheduler, "embeddinggemma2", item)
            self.assertEqual(err.exception.info["code"], "unsupported_modality")

    def test_granularity_overrides_and_reductions(self):
        with self.assertRaises(Failure):
            experiment_items("e5", ["abc"], span_pairs_granularity="layer")
        with self.assertRaises(ValidationError):
            ExperimentItem(input="x", span_pairs_granularity="sum")
        items = [ExperimentItem(input="a", span_pairs=[PAIR], attention_stats=True),
                 ExperimentItem(input="b", span_pairs=[PAIR], span_pairs_granularity="head",
                                pad_gemm_rows=False)]
        a, b = experiment_items("e5", items, span_pairs_granularity="summary", pad_gemm_rows=True)
        self.assertNotIn("attention_stats", a)
        self.assertEqual(a["span_pairs_granularity"], "summary")
        self.assertTrue(a["pad_gemm_rows"])
        self.assertNotIn("span_pairs_granularity", b)
        self.assertNotIn("pad_gemm_rows", b)
        rows = [{"layer": i, "head": h, "span_mass": {"p": float(i % 6 == 5), "q": h / 4}}
                for i in range(24) for h in range(4)]
        self.assertIs(aggregate_masses("embeddinggemma2", rows, "head"), rows)
        self.assertEqual(aggregate_masses("embeddinggemma2", rows, "layer")[5],
                         {"layer": 5, "span_mass": {"p": 1.0, "q": 0.375}})
        self.assertEqual(aggregate_masses("embeddinggemma2", rows, "summary"), {
            "mean_all": {"p": 1/6, "q": 0.375}, "mean_full": {"p": 1.0, "q": 0.375},
            "mean_sliding": {"p": 0.0, "q": 0.375}})
        self.assertEqual(set(aggregate_masses("qwen3", rows, "summary")), {"mean_all"})


class Selectors(unittest.IsolatedAsyncioTestCase):
    async def test_complement_and_specials(self):
        get_layout = AsyncMock(return_value={**layout([b"a", b"b", b"c"]), "first_is_bos": True, "last_is_eos": True})
        body = {"parts": [{"text": "abc"}], "rules": [
            {**BLOCK, "query": {"match_text": "b", "occurrence": 0, "invert": True}, "key": {"special": "bos"}},
            {**BLOCK, "query": {"special": "eos", "invert": True}, "key": {"char_span": [1, 2]}}]}
        details = await RequestSpans().resolve(body, get_layout)
        self.assertEqual(details["rules"], [
            {"index": 0, "query": [[0, 2], [3, 5]], "key": [0, 1]},
            {"index": 1, "query": [[0, 4]], "key": [2, 3]}])
        self.assertEqual(body["rules"][0]["query"]["kind"], "ranges")
        self.assertEqual(body["rules"][1]["query"], {"kind": "range", "start": 0, "end": 4})
        get_layout.assert_awaited_once()
        self.assertEqual(body["layout_id"], "a" * 64)

    async def test_missing_controls_and_empty_inversion(self):
        for special in ("bos", "eos"):
            get_layout = AsyncMock(return_value={**layout([b"x"]), "first_is_bos": False, "last_is_eos": False})
            body = {"parts": [{"text": "x"}], "rules": [{**BLOCK, "key": {"special": special}}]}
            with self.assertRaises(Failure):
                await RequestSpans().resolve(body, get_layout)
        meta = layout([b"a", b"b"])
        self.assertEqual(complement({"kind": "part", "part": 0}, meta),
                         [{"start": 0, "end": 1}, {"start": 3, "end": 4}])
        for selector in (ALL, {"start": 0, "end": 5}, {"kind": "part", "part": 1}):
            with self.assertRaises(Failure):
                complement(selector, meta)


class CompactJobs(unittest.IsolatedAsyncioTestCase):
    def test_paging_limits_and_replay(self):
        jobs = SweepJobs()
        for vectors in (False, True):
            job = SweepJob("e5", 128, vectors=vectors, state="completed")
            jobs.jobs[job.job_id] = job
            for i in range(128):
                job.append({"index": i, "resolved_spans": {"pool_span": [0, 1]}})
            self.assertEqual(len(jobs.get(job.job_id, 0, 32)["items"]), 32)
            with self.assertRaises(Failure):
                jobs.get(job.job_id, 0, 33)
            with self.assertRaises(Failure):
                jobs.get(job.job_id, 0, 129, False)
            if vectors:
                with self.assertRaises(Failure):
                    jobs.get(job.job_id, 0, 33, False)
                self.assertNotIn("native_summary", job.status())
            else:
                page = jobs.get(job.job_id, 0, 128, False)
                self.assertEqual(page["items"], [{"index": i} for i in range(128)])
                self.assertIsNone(page["next_offset"])
                self.assertIn("resolved_spans", jobs.get(job.job_id, 0, 1)["items"][0])
                with patch("sweeps.MAX_PAGE_BYTES", 27):
                    self.assertEqual(jobs.get(job.job_id, 0, 128, False)["next_offset"], 2)
                with patch("sweeps.MAX_SWEEP_BYTES", job.size):
                    with self.assertRaises(Failure):
                        job.set_native({"raw_norm": 1})

    def test_reference_validation(self):
        for item, refs in ((prepared(), []), (prepared(layout_id="a" * 64), ["r"]),
                           (prepared(rules=[{**BLOCK, "diagonal": True}]), ["r"])):
            with self.assertRaises(Failure):
                Sweep("e5", ["a"], [item], "float", None, False, refs, True)

    async def test_native_summary_and_reference_conditions(self):
        seen = []
        probes = [{"layer": 2, "raw_norm": 4.0}]

        class Fake:
            async def interactive(self, model, items, **kwargs):
                item, = items
                masked = bool(item["mask"])
                reference = item["parts"][0]["text"] == "ref"
                seen.append((reference, masked))
                v = [0, 1] if masked else [1, 0]
                return [{"dimension": 2, "token_count": 1, "resolved_spans": {"body": [0, 1], "prefix": None, "title": None},
                         "embedding": encode_f32(v), "raw_norm": 1 + masked,
                         **({"layer_probes": probes} if "layer_probe_layers" in item else {})}]

        item = {**prepared(preset="causal"), "layer_probe_layers": [2]}
        for symmetric in (False, True):
            seen.clear()
            plan = Sweep("e5", ["causal"], [item], "float", None, False, ["ref"], symmetric)
            jobs = SweepJobs()
            receipt = jobs.start(Fake(), plan)
            self.assertIsNone(receipt["native_summary"])
            await jobs.task
            page = jobs.get(receipt["job_id"], 0, 1)
            self.assertEqual(page["native_summary"], {"raw_norm": 1, "layer_probes": probes, "cos_vs_refs": [1]})
            self.assertEqual(page["items"][0]["cos_vs_refs"], [float(symmetric)])
            self.assertEqual(seen, [(False, False), (True, False), (False, True)] + ([(True, True)] if symmetric else []))
            await jobs.close()


if __name__ == "__main__":
    unittest.main()
