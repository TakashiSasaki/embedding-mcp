import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import httpx

from contracts import ASSET_LOCK, Failure, ROOT
from limits import check_arguments
import main
from storage import Storage
from tokenizers_engine import TOKENIZER_SPECS, TokenizerRegistry


class _FakeWorker:
    version = "0.9.0-dev+local.test"
    assets = ROOT / ".assets"


class _FakeScheduler:
    def __init__(self, storage):
        self.worker = _FakeWorker()
        self.storage = storage
        self.task = None

    def status(self):
        return {"pid": None, "model": None, "loaded": False}


class TokenizerEngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = TokenizerRegistry(ROOT / ".assets")

    def test_list_all_thirteen_tokenizers(self):
        listing = self.registry.list_tokenizers()["tokenizers"]
        self.assertEqual(len(listing), 13)
        self.assertEqual({item["id"] for item in listing}, set(TOKENIZER_SPECS))
        for item in listing:
            self.assertTrue(item["assets_present"], f"Missing asset for {item['id']}")
            self.assertIsInstance(item["vocab_size"], int)
            self.assertGreater(item["vocab_size"], 10000)

        filtered = self.registry.list_tokenizers(family="openai")["tokenizers"]
        self.assertEqual({item["id"] for item in filtered}, {"o200k_base", "cl100k_base"})
        wp = self.registry.list_tokenizers(algorithm="wordpiece")["tokenizers"]
        self.assertEqual({item["id"] for item in wp}, {"bert_base_uncased", "mbert_cased"})

    def test_all_tokenizers_load_and_encode_decode(self):
        sample = "東京の桜は春に満開になる。Hello, world! 🚀 def f(x): return x + 1"
        for tid in TOKENIZER_SPECS:
            res = self.registry.tokenize(tid, sample, include_tokens=True, include_offsets=True, include_bytes=True)
            self.assertEqual(res["tokenizer"], tid)
            self.assertGreater(res["token_count"], 0)
            self.assertEqual(len(res["token_ids"]), res["token_count"])
            self.assertEqual(len(res["tokens"]), res["token_count"])
            self.assertEqual(len(res["offsets"]), res["token_count"])
            self.assertEqual(len(res["special_token_mask"]), res["token_count"])
            self.assertEqual(len(res["bytes_hex"]), res["token_count"])
            self.assertEqual(res["char_count"], len(sample))
            self.assertEqual(res["utf8_byte_count"], len(sample.encode("utf-8")))
            detok = self.registry.detokenize(tid, res["token_ids"], include_per_token=True)
            self.assertEqual(len(detok["pieces"]), res["token_count"])
            if tid not in ("bert_base_uncased", "mbert_cased"):
                self.assertTrue(res["roundtrip_exact"], f"Expected exact roundtrip for {tid}")
                self.assertEqual(detok["text"], sample, f"Detokenize mismatch for {tid}")

    def test_empty_string_handling(self):
        for tid in ("o200k_base", "qwen3", "bert_base_uncased"):
            res = self.registry.tokenize(tid, "", add_special_tokens=False)
            self.assertEqual(res["token_count"], 0)
            self.assertIsNone(res["chars_per_token"])
            self.assertIsNone(res["bytes_per_token"])
            self.assertTrue(res["roundtrip_exact"])
        bert_sp = self.registry.tokenize("bert_base_uncased", "", add_special_tokens=True)
        self.assertEqual(bert_sp["tokens"], ["[CLS]", "[SEP]"])
        self.assertEqual(bert_sp["special_token_mask"], [True, True])

    def test_utf8_split_detection_and_hex_display(self):
        jp = "東京の桜"
        gpt2 = self.registry.tokenize("gpt2", jp, include_tokens=True, include_bytes=True)
        self.assertGreater(gpt2["utf8_split_count"], 0)
        self.assertTrue(any("<0x" in tok for tok in gpt2["tokens"]))
        self.assertTrue(gpt2["roundtrip_exact"])
        self.assertEqual(self.registry.detokenize("gpt2", gpt2["token_ids"])["text"], jp)

        o200k = self.registry.tokenize("o200k_base", "桜餅", include_tokens=True, include_offsets=True, include_bytes=True)
        self.assertEqual(len(o200k["byte_spans"]), o200k["token_count"])
        self.assertEqual(o200k["byte_spans"][-1][1], len("桜餅".encode("utf-8")))
        self.assertTrue(o200k["roundtrip_exact"])

    def test_special_tokens_literal_protection(self):
        for tid, literal in (
            ("o200k_base", "<|endoftext|>"),
            ("cl100k_base", "<|endoftext|>"),
            ("gpt2", "<|endoftext|>"),
            ("qwen3", "<|endoftext|>"),
            ("llama3", "<|begin_of_text|>"),
            ("gemma3", "<bos>"),
            ("bert_base_uncased", "[CLS]"),
        ):
            safe = self.registry.tokenize(tid, literal, add_special_tokens=False, allow_special_tokens_in_text=False)
            self.assertGreater(safe["token_count"], 1, f"{tid} should split literal {literal} when disallowed")
            self.assertFalse(any(safe["special_token_mask"]))

            allowed = self.registry.tokenize(tid, literal, add_special_tokens=False, allow_special_tokens_in_text=True)
            self.assertEqual(allowed["token_count"], 1, f"{tid} should match special token {literal} when allowed")
            self.assertEqual(allowed["special_token_mask"], [True])

    def test_detokenize_validation_and_skip_special(self):
        # o200k_base has gap IDs between 199999 and 200018
        with self.assertRaises(Failure) as ctx:
            self.registry.detokenize("o200k_base", [200000])
        self.assertEqual(ctx.exception.info["code"], "invalid_input")

        with self.assertRaises(Failure) as ctx:
            self.registry.detokenize("gpt2", [999999])
        self.assertEqual(ctx.exception.info["code"], "invalid_input")

        bert_enc = self.registry.tokenize("bert_base_uncased", "hello world", add_special_tokens=True)
        decoded_skip = self.registry.detokenize("bert_base_uncased", bert_enc["token_ids"], skip_special_tokens=True)
        self.assertEqual(decoded_skip["text"], "hello world")
        self.assertEqual(decoded_skip["token_count"], bert_enc["token_count"] - 2)

    def test_compare_tokenizers(self):
        texts = ["東京の桜は春に満開になる。", "The quick brown fox jumps over the lazy dog."]
        cmp = self.registry.compare(list(TOKENIZER_SPECS), texts, include_tokens=False)
        self.assertEqual(cmp["text_count"], 2)
        self.assertEqual(len(cmp["results"]), 13)
        self.assertEqual(len(cmp["ranking_by_tokens"]), 13)
        totals = {r["tokenizer"]: r["total_tokens"] for r in cmp["results"]}
        ranked_totals = [totals[t] for t in cmp["ranking_by_tokens"]]
        self.assertEqual(ranked_totals, sorted(ranked_totals))

        with self.assertRaises(Failure) as ctx:
            self.registry.compare(["gpt2", "gpt2"], texts)
        self.assertEqual(ctx.exception.info["code"], "invalid_input")

    def test_inspect_vocab(self):
        res = self.registry.inspect_vocab("llm_jp_3", query="東京", limit=10)
        self.assertGreater(res["match_count"], 0)
        self.assertTrue(any("東京" in m["decoded"] for m in res["matches"]))

        qwen_jp = self.registry.inspect_vocab("qwen3", query="日本", limit=10)
        self.assertGreater(qwen_jp["match_count"], 0)
        self.assertTrue(any("日本" in m["decoded"] for m in qwen_jp["matches"]))

        o200k_exact = self.registry.inspect_vocab("o200k_base", tokens=["<|endoftext|>", "Hello"])
        self.assertEqual(o200k_exact["match_count"], 2)
        ids = [m["id"] for m in o200k_exact["matches"]]
        self.assertIn(199999, ids)

        by_id = self.registry.inspect_vocab("gpt2", token_ids=[50256, 999999])
        self.assertEqual(by_id["match_count"], 1)
        self.assertEqual(by_id["missing_ids"], [999999])

        with self.assertRaises(Failure) as ctx:
            self.registry.inspect_vocab("gpt2")
        self.assertEqual(ctx.exception.info["code"], "invalid_input")

    def test_tamper_and_missing_asset_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_assets = Path(tmp)
            reg = TokenizerRegistry(tmp_assets)
            with self.assertRaises(Failure) as ctx:
                reg.tokenize("gpt2", "hello")
            self.assertEqual(ctx.exception.info["code"], "asset_missing")

            src = ROOT / ".assets/tokenizers/gpt2/tokenizer.json"
            dst = tmp_assets / "tokenizers/gpt2/tokenizer.json"
            dst.parent.mkdir(parents=True)
            shutil.copy2(src, dst)
            # Same-size single-byte flip must fail SHA-256 verification
            data = bytearray(dst.read_bytes())
            data[-1] ^= 0x01
            dst.write_bytes(bytes(data))
            with self.assertRaises(Failure) as ctx:
                reg.tokenize("gpt2", "hello")
            self.assertEqual(ctx.exception.info["code"], "asset_invalid")

    def test_limits_expected_counts(self):
        with self.assertRaises(Failure) as ctx:
            check_arguments("compare_tokenizers", {
                "tokenizers": ["o200k_base"],
                "texts": ["a", "b"],
                "expected_text_count": 3,
            })
        self.assertEqual(ctx.exception.info["code"], "count_mismatch")

        with self.assertRaises(Failure) as ctx:
            check_arguments("compare_tokenizers", {
                "tokenizers": ["o200k_base"],
                "texts": ["a"],
                "expected_tokenizer_count": 2,
            })
        self.assertEqual(ctx.exception.info["code"], "count_mismatch")


class TokenizerMcpEndpointTests(unittest.IsolatedAsyncioTestCase):
    async def test_mcp_tools_http_and_privacy_logging(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Storage(Path(tmp) / "test.sqlite3", 3600)
            try:
                app = main.create_app(_FakeScheduler(store), port=18765, token=None)
                transport = httpx.ASGITransport(app=app)
                headers = {
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                }
                async with app.router.lifespan_context(app), httpx.AsyncClient(
                    transport=transport, base_url="http://127.0.0.1:18765"
                ) as client:
                    # Public metadata route
                    pub = await client.get("/tokenizers.json")
                    self.assertEqual(pub.status_code, 200)
                    self.assertEqual(len(pub.json()["tokenizers"]), 13)

                    async def rpc(method, params):
                        resp = await client.post(
                            "/mcp",
                            json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
                            headers=headers,
                        )
                        self.assertEqual(resp.status_code, 200)
                        return resp.json()["result"]

                    init = await rpc("initialize", {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "1"},
                    })
                    headers["MCP-Protocol-Version"] = init["protocolVersion"]

                    tools = (await rpc("tools/list", {}))["tools"]
                    self.assertEqual(len(tools), 23)
                    names = {t["name"] for t in tools}
                    self.assertTrue(
                        {"list_tokenizers", "tokenize", "detokenize", "compare_tokenizers", "inspect_vocab"} <= names
                    )

                    logged = []
                    with patch.object(main.logger, "info", side_effect=lambda fmt, payload: logged.append(json.loads(payload))):
                        # Raw JSON-looking string must remain text via TextArguments
                        secret = '{"text":"TOP_SECRET_PAYLOAD"}'
                        res = await rpc("tools/call", {
                            "name": "tokenize",
                            "arguments": {"tokenizer": "o200k_base", "text": secret},
                        })
                        self.assertFalse(res.get("isError"), res)
                        data = res["structuredContent"]
                        self.assertTrue(data["roundtrip_exact"])

                        detok = await rpc("tools/call", {
                            "name": "detokenize",
                            "arguments": {"tokenizer": "o200k_base", "token_ids": data["token_ids"]},
                        })
                        self.assertFalse(detok.get("isError"), detok)
                        self.assertEqual(detok["structuredContent"]["text"], secret)

                        vocab = await rpc("tools/call", {
                            "name": "inspect_vocab",
                            "arguments": {"tokenizer": "qwen3", "query": "SECRET_QUERY_XYZ", "limit": 5},
                        })
                        self.assertFalse(vocab.get("isError"), vocab)

                        cmp = await rpc("tools/call", {
                            "name": "compare_tokenizers",
                            "arguments": {
                                "tokenizers": ["o200k_base", "qwen3", "llm_jp_3"],
                                "texts": ["東京の桜", "Hello"],
                                "expected_tokenizer_count": 3,
                                "expected_text_count": 2,
                            },
                        })
                        self.assertFalse(cmp.get("isError"), cmp)
                        self.assertEqual(len(cmp["structuredContent"]["results"]), 3)

                        status = await rpc("tools/call", {"name": "runtime_status", "arguments": {}})
                        self.assertIsNone(status["structuredContent"]["pid"])

                    serialized_logs = json.dumps(logged)
                    self.assertNotIn("TOP_SECRET_PAYLOAD", serialized_logs)
                    self.assertNotIn("SECRET_QUERY_XYZ", serialized_logs)
                    tok_events = [e for e in logged if e["tool"] == "tokenize"]
                    self.assertEqual(len(tok_events), 1)
                    self.assertEqual(tok_events[0]["tokenizer"], "o200k_base")
                    self.assertEqual(tok_events[0]["outcome"], "ok")
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
