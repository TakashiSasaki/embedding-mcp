import base64
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import unittest

import httpx

from contracts import Failure, MODELS, ROOT, TaskText, encode_f32, experiment_items, normalized_item, render_embedding
from openai_embeddings import OpenAIEmbeddingClient, load_openai_api_key
from runtime import Scheduler
from similarity import compare, truncate
from storage import Storage
from tokenizers_engine import TokenizerRegistry


def _unit_vec(dim: int, seed: int = 1) -> list[float]:
    raw = [math.sin((i + 1) * seed) for i in range(dim)]
    norm = math.sqrt(math.fsum(x * x for x in raw))
    return [x / norm for x in raw]


def _make_mock_transport(handler):
    return httpx.MockTransport(handler)


class OpenAIEnvLoadingTests(unittest.TestCase):
    def test_reads_only_openai_key_from_private_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / "test.env"
            env_file.write_text("OPENAI_API_KEY=sk-test-secret-123\nOTHER_SECRET=do-not-load\n")
            os.chmod(env_file, 0o600)
            key = load_openai_api_key(env_file, environ={})
            self.assertEqual(key, "sk-test-secret-123")
            self.assertNotIn("OTHER_SECRET", os.environ)

    def test_rejects_world_readable_env_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / "insecure.env"
            env_file.write_text("OPENAI_API_KEY=sk-should-not-read\n")
            os.chmod(env_file, 0o644)
            key = load_openai_api_key(env_file, environ={})
            self.assertIsNone(key)

    def test_truncate_handles_none_raw_norm(self):
        vec = _unit_vec(1536, seed=3)
        full = {"dimension": 1536, "raw_norm": None, "embedding": encode_f32(vec)}
        part = truncate(full, 256)
        self.assertEqual(part["dimension"], 256)
        self.assertEqual(part["full_dimension"], 1536)
        self.assertIsNone(part["truncated_raw_norm"])
        sub = render_embedding(part, "float")["embedding"]
        self.assertAlmostEqual(sum(x * x for x in sub), 1.0, places=5)


class OpenAIEmbeddingsClientTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = TokenizerRegistry(ROOT / ".assets")

    async def test_inspect_offline_and_named_spans(self):
        client = OpenAIEmbeddingClient(self.registry, api_key="")
        item = normalized_item("text-embedding-3-small", TaskText(text="桜が咲く。", task="document", title="東京"))
        insp = await client.inspect_item("text-embedding-3-small", {**item, "include_tokens": True})
        self.assertNotIn("error", insp)
        self.assertEqual(insp["backend"], "openai")
        self.assertEqual(insp["token_count"], len(insp["tokens"]))
        self.assertEqual(insp["token_count"], len(insp["token_ids"]))
        self.assertIsNotNone(insp["resolved_spans"]["body"])
        self.assertIsNotNone(insp["resolved_spans"]["title"])

    async def test_rejects_whitebox_and_media_without_http(self):
        called = False

        def handler(_request):
            nonlocal called
            called = True
            return httpx.Response(500)

        client = OpenAIEmbeddingClient(self.registry, api_key="sk-test", transport=_make_mock_transport(handler))
        bad_items = [
            {**normalized_item("text-embedding-3-small", "hello"), "mask": {"preset": "causal"}},
            {**normalized_item("text-embedding-3-small", "hello"), "attention_stats": True},
            {"parts": [{"type": "image", "media_id": "media_" + "0" * 64}], "mask": None},
        ]
        for item in bad_items:
            res = (await client.embed_items("text-embedding-3-small", [item], 1e12))[0]
            self.assertIn("error", res)
            self.assertIn(res["error"]["code"], ("unsupported_feature", "unsupported_modality"))
        self.assertFalse(called)

    async def test_context_exceeded_preflight_without_http(self):
        called = False

        def handler(_request):
            nonlocal called
            called = True
            return httpx.Response(500)

        client = OpenAIEmbeddingClient(self.registry, api_key="sk-test", transport=_make_mock_transport(handler))
        long_text = "a " * 9000
        item = normalized_item("text-embedding-3-large", long_text)
        res = (await client.embed_items("text-embedding-3-large", [item], 1e12))[0]
        self.assertEqual(res["error"]["code"], "context_exceeded")
        self.assertFalse(called)

    async def test_embed_batch_and_compare_mrl_single_call(self):
        calls = []

        def handler(request: httpx.Request):
            body = json.loads(request.content.decode())
            calls.append(body)
            model = body["model"]
            dim = MODELS[model]["dimension"]
            assert body["encoding_format"] == "base64"
            assert request.headers["authorization"] == "Bearer sk-mock"
            data = [
                {"index": i, "embedding": encode_f32(_unit_vec(dim, seed=i + 1))}
                for i in range(len(body["input"]))
            ]
            return httpx.Response(200, json={"data": data})

        client = OpenAIEmbeddingClient(self.registry, api_key="sk-mock", transport=_make_mock_transport(handler))

        class _StubWorker:
            version = "0.9.0-dev+local.test"

        with tempfile.TemporaryDirectory() as tmp:
            store = Storage(Path(tmp) / "test.sqlite3", 3600)
            try:
                sched = Scheduler(_StubWorker(), store, openai_client=client)
                cmp = await compare(
                    sched,
                    "text-embedding-3-large",
                    queries=["東京の桜"],
                    documents=["春に咲く花", "冬の雪"],
                    output_dims=[3072, 1536, 512, 256],
                )
                self.assertEqual(len(calls), 1)
                self.assertEqual(cmp["engine_version"], "openai-api")
                self.assertEqual([r["dimension"] for r in cmp["results"]], [3072, 1536, 512, 256])
                self.assertEqual(cmp["inference_count"], 3)
            finally:
                store.close()

    async def test_retry_429_and_auth_error_no_secret_leak(self):
        attempts = 0

        def handler_429(_request):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(429, headers={"retry-after": "0.01"})
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": encode_f32(_unit_vec(1536, 7))}]})

        client = OpenAIEmbeddingClient(self.registry, api_key="sk-super-secret", transport=_make_mock_transport(handler_429))
        item = normalized_item("text-embedding-3-small", "hello")
        res = (await client.embed_items("text-embedding-3-small", [item], 1e12))[0]
        self.assertNotIn("error", res)
        self.assertEqual(attempts, 2)
        self.assertEqual(res["dimension"], 1536)

        def handler_401(_request):
            return httpx.Response(401, json={"error": {"message": "bad key sk-super-secret"}})

        auth_client = OpenAIEmbeddingClient(self.registry, api_key="sk-super-secret", transport=_make_mock_transport(handler_401))
        err = (await auth_client.embed_items("text-embedding-3-small", [item], 1e12))[0]
        self.assertEqual(err["error"]["code"], "upstream_auth_error")
        self.assertNotIn("sk-super-secret", json.dumps(err))

    async def test_missing_api_key_returns_model_unavailable(self):
        client = OpenAIEmbeddingClient(self.registry, api_key="")
        item = normalized_item("text-embedding-3-small", "hello")
        res = (await client.embed_items("text-embedding-3-small", [item], 1e12))[0]
        self.assertEqual(res["error"]["code"], "model_unavailable")

    def test_whitebox_option_priority_over_cross_parameter_validation(self):
        cases = [
            {"return_layer_vectors": True},
            {"span_pairs_granularity": "layer"},
            {"position_ids": [0], "reset_span_positions": [0, 1]},
            {"return_token_states_span": [0, 5000]},
        ]
        for kwargs in cases:
            with self.assertRaises(Failure) as ctx:
                experiment_items("text-embedding-3-small", ["hello"], **kwargs)
            self.assertEqual(ctx.exception.info["code"], "unsupported_feature", kwargs)


if __name__ == "__main__":
    unittest.main()
