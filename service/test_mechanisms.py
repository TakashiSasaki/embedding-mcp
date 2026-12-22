"""Fast contract, offset and deadline tests without loading weights."""
import asyncio
import base64
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic import ValidationError

from contracts import AttentionMask, EmbeddingItem, ExperimentItem, Failure, experiment_items, normalized_item
from runtime import Worker
from spans import RequestSpans, TokenOffsets
from sweeps import Sweep, SweepJob, SweepJobs


def layout(pieces):
    n = len(pieces)
    return {"layout_id": "a" * 64, "token_count": n + 2,
            "spans": [{"start": 0, "end": 1, "parts": []}, {"start": 1, "end": 1+n, "parts": [0]},
                      {"start": n+1, "end": n+2, "parts": []}],
            "piece_bytes": [base64.b64encode(x).decode() for x in [b"<s>", *pieces, b"</s>"]]}


class Contracts(unittest.TestCase):
    def test_part_mask(self):
        legacy = {"action": "block", "query": {"kind": "all"}, "key": {"kind": "part", "part": 0}}
        raw = normalized_item("e5", EmbeddingItem(input="a", mask=AttentionMask(rules=[legacy])))
        self.assertEqual(raw["mask"], {"layout_id": None, "rules": [{**legacy, "heads": "all", "layers": "all"}]})

    def test_scope_and_bias(self):
        rule = {"query": {"match_text": "abc"}, "key": [0, 1], "bias": 0.0, "heads": [1, 0, 1]}
        mask = AttentionMask(rules=[rule])
        raw = normalized_item("e5", EmbeddingItem(input="abc", mask=mask))["mask"]["rules"][0]
        self.assertEqual(raw["heads"], [0, 1])
        self.assertEqual(raw["action"], "bias")
        self.assertEqual(raw["bias"], 0)
        for changes in ({"query_heads": [1]}, {"bias": True}, {"bias": float("inf")}, {"action": "block"},
                        {"action": "allow"}, {"bias": None}, {"key": [0, 1, 2]}):
            with self.assertRaises(ValidationError):
                AttentionMask(rules=[{**rule, **changes}])

    def test_option_conflicts(self):
        pair = {"name": "a", "query_span": [0, 1], "key_span": [0, 1]}
        for v in ({"position_ids": [0], "reset_span_positions": [0, 1]}, {"return_layer_vectors": True},
                  {"span_pairs": [pair, pair]}):
            with self.assertRaises(Failure):
                experiment_items("e5", [ExperimentItem(input="x", **v)])
        with self.assertRaises(ValidationError):
            ExperimentItem(input="x", position_ids=[True])
        with self.assertRaises(Failure):
            experiment_items("e5", [ExperimentItem(input="x", return_token_states_span=[0, 1025])] * 2)

    def test_offsets(self):
        encoded = "a😀b".encode()
        ref = TokenOffsets("a😀b", layout([encoded[:2], encoded[2:3], encoded[3:]]))
        self.assertEqual(ref.resolve({"char_span": [1, 2]}), {"start": 1, "end": 4})
        self.assertEqual(ref.resolve({"char_span": [2, 3]}), {"start": 3, "end": 4})
        ref = TokenOffsets("Ｆ   A\u030a", layout([b" F", " Å".encode()]))
        self.assertEqual(ref.resolve({"char_span": [4, 6]}), {"start": 2, "end": 3})
        ref = TokenOffsets("bank bank", layout([b" bank", b" bank"]))
        self.assertEqual(ref.resolve({"match_text": "bank", "occurrence": 1}), {"start": 2, "end": 3})
        with self.assertRaises(Failure):
            TokenOffsets("ambiguous", layout([b"<unk>"]))


class SweepTests(unittest.IsolatedAsyncioTestCase):
    async def test_budget_expired_during_cold_load(self):
        worker = MagicMock(spec=Worker)
        worker.client = AsyncMock()
        with self.assertRaises(Failure) as error:
            await Worker.request(worker, "e5", False, {}, False, asyncio.get_running_loop().time() + 3,
                                 cancelled=lambda: True)
        self.assertEqual(error.exception.info["code"], "deadline_exceeded")
        worker.ensure.assert_awaited_once()
        worker.client.post.assert_not_called()
        worker.stop.assert_not_called()
        self.assertGreater(worker.last_used, 0)

    async def test_page_byte_limit_preserves_large_item(self):
        jobs = SweepJobs()
        job = SweepJob("e5", 3, state="completed")
        jobs.jobs[job.job_id] = job
        for i in range(3):
            job.append({"i": i})
        with patch("sweeps.MAX_PAGE_BYTES", 3):
            page = jobs.get(job.job_id, 0, 3)
            self.assertEqual(page["items"], [{"i": 0}])
            self.assertEqual(page["next_offset"], 1)
        end = jobs.get(job.job_id, page["next_offset"], 3)
        self.assertEqual(end["items"], [{"i": 1}, {"i": 2}])
        self.assertIsNone(end["next_offset"])

    async def test_preflight_and_real_row_limit(self):
        scope = RequestSpans(remaining_rows=3)
        preflight = AsyncMock(return_value=layout([b"a", b"b"]))
        for _ in range(2):
            body = {"parts": [{"text": "ab"}], "return_token_states_span": {"char_span": [0, 2]}}
            if scope.remaining_rows == 3:
                await scope.resolve(body, preflight)
                scope.record(body)
            else:
                with self.assertRaises(Failure):
                    await scope.resolve(body, preflight)
        self.assertEqual(preflight.await_count, 1)
        self.assertEqual(scope.remaining_rows, 1)

    async def test_partial_preserves_item_errors_and_cancels_wait(self):
        class Scheduler:
            sweep_slots = 0
            sync_timeout = 0.1

            async def interactive(self, model, items, **kwargs):
                if items[0]["i"] == 0:
                    return [{"error": {"code": "invalid_input"}}]
                await asyncio.Event().wait()

        scheduler = Scheduler()
        for budget in (None, 0.05, 60):
            sweep = Sweep("e5", ["a", "b", "c"], [{"i": i, "parts": [{"text": "x"}]} for i in range(3)], "float", budget, True, None)
            res = await asyncio.wait_for(sweep.synchronous(scheduler), timeout=1)
            self.assertEqual(res["completed_count"], 1)
            self.assertEqual(res["remaining_indices"], [1, 2])
            self.assertTrue(res["partial"])
            self.assertEqual(res["items"][0]["name"], "a")
            self.assertEqual(scheduler.sweep_slots, 0)

    async def test_expiry_and_bounds(self):
        jobs = SweepJobs(ttl=0.1)
        plan = Sweep("e5", ["a"], [{"parts": [{"text": "x"}]}], "float", 0.0001, True, None)
        receipt = jobs.start(None, plan)
        with self.assertRaises(Failure):
            jobs.start(None, plan)
        await jobs.task
        self.assertEqual(jobs.get(receipt["job_id"], 0, 1)["state"], "partial")
        with self.assertRaises(Failure):
            jobs.get(receipt["job_id"], 1, 1)
        with patch("sweeps.MAX_RETAINED_SWEEPS", 1):
            with self.assertRaises(Failure):
                jobs.start(None, plan)
        with patch("sweeps.MAX_SWEEP_BYTES", 4):
            with self.assertRaises(Failure):
                SweepJob("e5", 1).append({"a": 1})
        await asyncio.sleep(0.15)
        self.assertEqual(jobs.status()["retained"], 0)
        await jobs.close()


if __name__ == "__main__":
    unittest.main()
