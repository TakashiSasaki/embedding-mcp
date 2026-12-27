import asyncio
import base64
import json
import math
import os
from pathlib import Path
import sqlite3
import stat
import struct
import tempfile
import time
import unittest

import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
import uvicorn

from contracts import Failure, MODELS, ROOT, TaskText, encode_f32, experiment_items, normalized_item, render_embedding
import main
from openai_embeddings import OpenAIEmbeddingCache, OpenAIEmbeddingClient, load_openai_api_key, openai_cache_key
from runtime import CallTimings, Scheduler, current_call_timings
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


class OpenAIEmbeddingCacheTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = TokenizerRegistry(ROOT / ".assets")

    def test_cache_key_discriminates_all_parameters(self):
        base = openai_cache_key(base_url="https://api.openai.com/v1", model="text-embedding-3-small", text="hello")
        same_slash = openai_cache_key(base_url="https://api.openai.com/v1/", model="text-embedding-3-small", text="hello")
        self.assertEqual(base, same_slash)
        diff_model = openai_cache_key(base_url="https://api.openai.com/v1", model="text-embedding-3-large", text="hello")
        diff_url = openai_cache_key(base_url="https://example.invalid/v1", model="text-embedding-3-small", text="hello")
        diff_text = openai_cache_key(base_url="https://api.openai.com/v1", model="text-embedding-3-small", text="hello!")
        diff_params = openai_cache_key(
            base_url="https://api.openai.com/v1",
            model="text-embedding-3-small",
            text="hello",
            upstream_params={"dimensions": 512},
        )
        self.assertEqual(len({base, diff_model, diff_url, diff_text, diff_params}), 5)

    async def test_exact_hit_mrl_reuse_and_parameter_discrimination(self):
        calls = []

        def handler(request: httpx.Request):
            body = json.loads(request.content.decode())
            calls.append((str(request.url), body["model"], list(body["input"])))
            dim = MODELS[body["model"]]["dimension"]
            seed_base = 10 if body["model"] == "text-embedding-3-small" else 50
            data = [
                {"index": i, "embedding": encode_f32(_unit_vec(dim, seed=seed_base + len(calls) + i))}
                for i in range(len(body["input"]))
            ]
            return httpx.Response(200, json={"data": data})

        client = OpenAIEmbeddingClient(self.registry, api_key="sk-mock", transport=_make_mock_transport(handler))
        titled_a = normalized_item("text-embedding-3-small", TaskText(text="桜", task="document", title="東京"))
        raw_same = normalized_item("text-embedding-3-small", "東京\n桜")
        titled_b = normalized_item("text-embedding-3-small", TaskText(text="桜", task="document", title="京都"))
        untitled = normalized_item("text-embedding-3-small", TaskText(text="桜", task="document"))

        # First call fetches full 1536-d vector and returns truncated 512-d.
        first = (await client.embed_items("text-embedding-3-small", [{**titled_a, "output_dim": 512}], 1e12))[0]
        self.assertFalse(first["cached"])
        self.assertEqual(first["dimension"], 512)
        self.assertEqual(first["full_dimension"], 1536)
        self.assertIsNotNone(first["resolved_spans"]["title"])
        self.assertEqual(len(calls), 1)

        # Second call with different output_dim hits cache and preserves bit-exact truncation.
        second, stats = await client.embed_items_with_stats(
            "text-embedding-3-small", [{**titled_a, "output_dim": 256}], 1e12
        )
        self.assertTrue(second[0]["cached"])
        self.assertEqual(second[0]["dimension"], 256)
        self.assertEqual(stats, {"api_inputs": 0, "cache_hits": 1, "cache_misses": 0})
        self.assertEqual(len(calls), 1)
        # Same call at 512-d matches first bit-for-bit.
        again_512 = (await client.embed_items("text-embedding-3-small", [{**titled_a, "output_dim": 512}], 1e12))[0]
        self.assertTrue(again_512["cached"])
        self.assertEqual(again_512["embedding"], first["embedding"])
        self.assertEqual(again_512["truncated_norm"], first["truncated_norm"])

        # Raw text with identical formatted_text shares the cached vector while keeping its own spans/layout_id.
        raw_res = (await client.embed_items("text-embedding-3-small", [raw_same], 1e12))[0]
        self.assertTrue(raw_res["cached"])
        self.assertIsNone(raw_res["resolved_spans"]["title"])
        self.assertNotEqual(raw_res["layout_id"], first["layout_id"])
        self.assertEqual(len(calls), 1)

        # Different title, untitled, different model, and different base_url must miss.
        for model, item in [
            ("text-embedding-3-small", titled_b),
            ("text-embedding-3-small", untitled),
            ("text-embedding-3-large", titled_a),
        ]:
            res = (await client.embed_items(model, [item], 1e12))[0]
            self.assertFalse(res["cached"])
        self.assertEqual(len(calls), 4)

        alt_client = OpenAIEmbeddingClient(
            self.registry,
            api_key="sk-mock",
            base_url="https://alt.example.invalid/v1",
            transport=_make_mock_transport(handler),
            cache=client.cache,
        )
        alt_res = (await alt_client.embed_items("text-embedding-3-small", [titled_a], 1e12))[0]
        self.assertFalse(alt_res["cached"])
        self.assertEqual(len(calls), 5)

    async def test_batch_dedup_and_singleflight_coalescing(self):
        calls = []

        async def handler(request: httpx.Request):
            body = json.loads(request.content.decode())
            calls.append(list(body["input"]))
            await asyncio.sleep(0.05)
            data = [
                {"index": i, "embedding": encode_f32(_unit_vec(1536, seed=20 + i))}
                for i in range(len(body["input"]))
            ]
            return httpx.Response(200, json={"data": data})

        client = OpenAIEmbeddingClient(self.registry, api_key="sk-mock", transport=_make_mock_transport(handler))
        batch_items = [normalized_item("text-embedding-3-small", t) for t in ("alpha", "beta", "alpha", "beta")]
        res, stats = await client.embed_items_with_stats("text-embedding-3-small", batch_items, 1e12)
        self.assertEqual(calls, [["alpha", "beta"]])
        self.assertEqual(stats["api_inputs"], 2)
        self.assertEqual(res[0]["embedding"], res[2]["embedding"])
        self.assertEqual(res[1]["embedding"], res[3]["embedding"])
        self.assertTrue(all(r["cached"] is False for r in res))

        # Concurrent singleflight for same uncached key triggers only 1 HTTP POST.
        calls.clear()
        gamma = normalized_item("text-embedding-3-small", "gamma")
        out_a, out_b = await asyncio.gather(
            client.embed_items_with_stats("text-embedding-3-small", [gamma], 1e12),
            client.embed_items_with_stats("text-embedding-3-small", [gamma], 1e12),
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0], ["gamma"])
        self.assertEqual(out_a[0][0]["embedding"], out_b[0][0]["embedding"])
        cached_flags = sorted([out_a[0][0]["cached"], out_b[0][0]["cached"]])
        self.assertEqual(cached_flags, [False, True])
        self.assertEqual(out_a[1]["api_inputs"] + out_b[1]["api_inputs"], 1)

    async def test_use_cache_false_bypasses_and_refreshes(self):
        seq = 0

        def handler(request: httpx.Request):
            nonlocal seq
            seq += 1
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": encode_f32(_unit_vec(1536, seed=100 + seq))}]})

        client = OpenAIEmbeddingClient(self.registry, api_key="sk-mock", transport=_make_mock_transport(handler))
        item = normalized_item("text-embedding-3-small", "refresh-me")
        r1 = (await client.embed_items("text-embedding-3-small", [item], 1e12))[0]
        r2 = (await client.embed_items("text-embedding-3-small", [{**item, "use_cache": False}], 1e12))[0]
        r3 = (await client.embed_items("text-embedding-3-small", [item], 1e12))[0]
        self.assertEqual(seq, 2)
        self.assertFalse(r1["cached"])
        self.assertFalse(r2["cached"])
        self.assertTrue(r3["cached"])
        self.assertNotEqual(r1["embedding"], r2["embedding"])
        self.assertEqual(r2["embedding"], r3["embedding"])

    async def test_persistent_sqlite_privacy_eviction_ttl_corruption_and_errors(self):
        secret_probe = "TOP_SECRET_CACHE_PLAINTEXT_PROBE_98765"
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "openai_cache.sqlite3"
            calls = 0

            def ok_handler(request: httpx.Request):
                nonlocal calls
                calls += 1
                body = json.loads(request.content.decode())
                return httpx.Response(200, json={
                    "data": [{"index": i, "embedding": encode_f32(_unit_vec(1536, seed=300 + calls + i))}
                             for i in range(len(body["input"]))]
                })

            cache = OpenAIEmbeddingCache(db_path, max_entries=2, memory_entries=1)
            client = OpenAIEmbeddingClient(self.registry, api_key="sk-mock", transport=_make_mock_transport(ok_handler), cache=cache)
            item = normalized_item("text-embedding-3-small", secret_probe)
            first = (await client.embed_items("text-embedding-3-small", [item], 1e12))[0]
            self.assertEqual(stat.S_IMODE(db_path.stat().st_mode), 0o600)
            cache.close()

            # Check no plaintext probe leaked to SQLite file or WAL.
            raw_bytes = db_path.read_bytes()
            wal = db_path.with_name(db_path.name + "-wal")
            if wal.exists():
                raw_bytes += wal.read_bytes()
            self.assertNotIn(secret_probe.encode("utf-8"), raw_bytes)

            # Reopen with failing transport: must hit durable SQLite cache without HTTP.
            def fail_handler(_request):
                raise AssertionError("HTTP must not be called on persistent cache hit")

            cache2 = OpenAIEmbeddingCache(db_path, max_entries=2, memory_entries=1)
            client2 = OpenAIEmbeddingClient(self.registry, api_key="sk-mock", transport=_make_mock_transport(fail_handler), cache=cache2)
            second = (await client2.embed_items("text-embedding-3-small", [item], 1e12))[0]
            self.assertTrue(second["cached"])
            self.assertEqual(second["embedding"], first["embedding"])
            self.assertEqual(cache2.stats()["entries"], 1)

            # LRU eviction: add two more entries (max_entries=2) so oldest is evicted.
            client2._transport = _make_mock_transport(ok_handler)
            await client2.embed_items("text-embedding-3-small", [normalized_item("text-embedding-3-small", "entry-2")], 1e12)
            await client2.embed_items("text-embedding-3-small", [normalized_item("text-embedding-3-small", "entry-3")], 1e12)
            self.assertEqual(cache2.stats()["entries"], 2)
            # Re-querying secret_probe must now miss and refetch.
            refetched = (await client2.embed_items("text-embedding-3-small", [item], 1e12))[0]
            self.assertFalse(refetched["cached"])

            # Corrupt blob self-healing.
            k = openai_cache_key(base_url=client2.base_url, model="text-embedding-3-small", text=secret_probe)
            with sqlite3.connect(db_path) as raw_conn:
                raw_conn.execute("UPDATE openai_embeddings_cache SET vector=? WHERE cache_key=?", (b"bad", k))
                raw_conn.commit()
            cache2._memory.clear()
            cache2._memory_bytes = 0
            healed = (await client2.embed_items("text-embedding-3-small", [item], 1e12))[0]
            self.assertFalse(healed["cached"])
            cache2.close()

            # max_bytes eviction.
            byte_db = Path(tmp) / "bytes_cache.sqlite3"
            byte_cache = OpenAIEmbeddingCache(byte_db, max_entries=100, max_bytes=1536 * 4)
            v1 = struct.pack("<1536f", *_unit_vec(1536, 1))
            v2 = struct.pack("<1536f", *_unit_vec(1536, 2))
            byte_cache.put_many([("k1", "text-embedding-3-small", 1536, v1), ("k2", "text-embedding-3-small", 1536, v2)])
            self.assertEqual(byte_cache.stats()["entries"], 1)
            self.assertEqual(byte_cache.stats()["bytes"], 1536 * 4)
            byte_cache.close()

            # TTL expiry.
            ttl_cache = OpenAIEmbeddingCache(Path(tmp) / "ttl_cache.sqlite3", ttl_seconds=0.05)
            ttl_cache.put_many([("tk", "text-embedding-3-small", 1536, v1)])
            self.assertIn("tk", ttl_cache.get_many(["tk"], model="text-embedding-3-small", dimension=1536))
            time.sleep(0.08)
            self.assertNotIn("tk", ttl_cache.get_many(["tk"], model="text-embedding-3-small", dimension=1536))
            self.assertEqual(ttl_cache.stats()["entries"], 0)
            ttl_cache.close()

            # Error responses must never be cached.
            err_cache = OpenAIEmbeddingCache(Path(tmp) / "err_cache.sqlite3")
            for status_code in (401, 429, 500):
                err_client = OpenAIEmbeddingClient(
                    self.registry,
                    api_key="sk-mock",
                    transport=_make_mock_transport(lambda _req, code=status_code: httpx.Response(code)),
                    cache=err_cache,
                )
                out = (await err_client.embed_items("text-embedding-3-small", [normalized_item("text-embedding-3-small", f"err-{status_code}")], 1e12))[0]
                self.assertIn("error", out)
            self.assertEqual(err_cache.stats()["entries"], 0)
            err_cache.close()

    async def test_mcp_http_tools_cache_end_to_end(self):
        calls = []

        def handler(request: httpx.Request):
            body = json.loads(request.content.decode())
            calls.append(list(body["input"]))
            dim = MODELS[body["model"]]["dimension"]
            data = [
                {"index": i, "embedding": encode_f32(_unit_vec(dim, seed=500 + len(calls) + i))}
                for i in range(len(body["input"]))
            ]
            return httpx.Response(200, json={"data": data})

        class _StubWorker:
            version = "0.9.0-dev+local.test"
            assets = ROOT / ".assets"
            threads = 4
            min_available_mib = 3072

            def identity(self, model, media):
                return {"model": model, "media": media}

            def status(self):
                return {"phase": "unloaded", "pid": None}

            async def maintain(self, _memory):
                pass

            async def stop(self, _reason):
                pass

        with tempfile.TemporaryDirectory() as tmp:
            import socket
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            cache = OpenAIEmbeddingCache(Path(tmp) / "openai_cache.sqlite3")
            client = OpenAIEmbeddingClient(self.registry, api_key="sk-mock", transport=_make_mock_transport(handler), cache=cache)
            store = Storage(Path(tmp) / "embeddings.sqlite3", 3600)
            async with Scheduler(_StubWorker(), store, openai_client=client) as scheduler:
                app = main.create_app(scheduler, port, None)
                config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
                server = uvicorn.Server(config)
                task = asyncio.create_task(server.serve())
                try:
                    while not server.started:
                        await asyncio.sleep(0.05)
                    url = f"http://127.0.0.1:{port}/mcp"
                    async with httpx.AsyncClient(timeout=15, trust_env=False) as http_client:
                        async with streamable_http_client(url, http_client=http_client, terminate_on_close=False) as (r, w, _):
                            async with ClientSession(r, w) as session:
                                await session.initialize()
                                tools = await session.list_tools()
                                self.assertEqual(len(tools.tools), 23)
                                models = (await session.call_tool("list_models", {})).structuredContent["models"]
                                oai = next(m for m in models if m["id"] == "text-embedding-3-small")
                                self.assertTrue(oai["text_experiments"]["cache_enabled"])

                                # 1. embed miss then hit + encoding="float" + output_dim=256 reuse
                                e1 = (await session.call_tool("embed", {"model": "text-embedding-3-small", "input": "東京"})).structuredContent
                                e2 = (await session.call_tool("embed", {"model": "text-embedding-3-small", "input": "東京", "encoding": "f32_base64", "output_dim": 256})).structuredContent
                                self.assertFalse(e1["cached"])
                                self.assertTrue(e2["cached"])
                                self.assertEqual(e2["dimension"], 256)
                                self.assertEqual(len(calls), 1)

                                # 2. embed_batch hits cached "東京" and fetches only "大阪"
                                b = (await session.call_tool("embed_batch", {"model": "text-embedding-3-small", "inputs": ["東京", "大阪"]})).structuredContent
                                self.assertEqual(calls[-1], ["大阪"])
                                self.assertTrue(b["items"][0]["cached"])
                                self.assertFalse(b["items"][1]["cached"])

                                # 3. compare_texts reuses both cached vectors with 0 API calls
                                c = (await session.call_tool("compare_texts", {
                                    "model": "text-embedding-3-small",
                                    "queries": ["東京"],
                                    "documents": ["大阪"],
                                    "output_dims": [1536, 256],
                                })).structuredContent
                                self.assertEqual(c["inference_count"], 2)
                                self.assertEqual(c["cache_hits"], 2)
                                self.assertEqual(c["api_inference_count"], 0)
                                self.assertTrue(c["queries"][0]["cached"])
                                self.assertEqual(len(calls), 2)

                                # 4. embed_set reuses both cached vectors with 0 API calls
                                s = (await session.call_tool("embed_set", {
                                    "model": "text-embedding-3-small",
                                    "inputs": ["東京", "大阪", "東京"],
                                })).structuredContent
                                self.assertEqual(s["inference_count"], 2)
                                self.assertEqual(s["cache_hits"], 2)
                                self.assertEqual(s["api_inference_count"], 0)
                                self.assertEqual(len(calls), 2)

                                # 5. submit_embedding_job reuses cached vector via scheduler
                                job = (await session.call_tool("submit_embedding_job", {
                                    "model": "text-embedding-3-small",
                                    "inputs": ["東京"],
                                    "idempotency_key": "cache-job-1",
                                })).structuredContent
                                for _ in range(50):
                                    st = (await session.call_tool("embedding_job_status", {"job_id": job["job_id"]})).structuredContent
                                    if st["state"] == "completed":
                                        break
                                    await asyncio.sleep(0.05)
                                self.assertEqual(st["state"], "completed")
                                job_item = (await session.call_tool("embedding_job_results", {"job_id": job["job_id"]})).structuredContent["items"][0]
                                self.assertTrue(job_item["cached"])
                                self.assertEqual(len(calls), 2)

                                # 6. use_cache=false refreshes via API
                                e3 = (await session.call_tool("embed", {"model": "text-embedding-3-small", "input": "東京", "use_cache": False})).structuredContent
                                self.assertFalse(e3["cached"])
                                self.assertEqual(len(calls), 3)

                                # 7. runtime_status reports openai_cache stats
                                rs = (await session.call_tool("runtime_status", {})).structuredContent
                                self.assertIn("openai_cache", rs)
                                self.assertTrue(rs["openai_cache"]["enabled"])
                                self.assertTrue(rs["openai_cache"]["persistent"])
                                self.assertEqual(rs["openai_cache"]["entries"], 2)
                                self.assertGreaterEqual(rs["openai_cache"]["hits"], 5)
                                self.assertIsNone(rs["pid"])
                finally:
                    server.should_exit = True
                    await task
                    store.close()
                    cache.close()

    async def test_call_timings_log_fields_include_openai_cache_counts(self):
        client = OpenAIEmbeddingClient(
            self.registry,
            api_key="sk-mock",
            transport=_make_mock_transport(lambda _req: httpx.Response(200, json={
                "data": [{"index": 0, "embedding": encode_f32(_unit_vec(1536, 77))}]
            })),
        )

        class _StubWorker:
            version = "0.9.0-dev+local.test"

        with tempfile.TemporaryDirectory() as tmp:
            store = Storage(Path(tmp) / "test.sqlite3", 3600)
            try:
                sched = Scheduler(_StubWorker(), store, openai_client=client)
                item = normalized_item("text-embedding-3-small", "timing-test")
                t1 = CallTimings()
                tok = current_call_timings.set(t1)
                try:
                    await sched.interactive("text-embedding-3-small", [item])
                finally:
                    current_call_timings.reset(tok)
                f1 = t1.log_fields(time.monotonic())
                self.assertEqual(f1["inference_count"], 1)
                self.assertEqual(f1["openai_cache_hits"], 0)
                self.assertEqual(f1["openai_cache_misses"], 1)

                t2 = CallTimings()
                tok = current_call_timings.set(t2)
                try:
                    await sched.interactive("text-embedding-3-small", [item])
                finally:
                    current_call_timings.reset(tok)
                f2 = t2.log_fields(time.monotonic())
                self.assertEqual(f2["inference_count"], 0)
                self.assertEqual(f2["openai_cache_hits"], 1)
                self.assertEqual(f2["openai_cache_misses"], 0)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
