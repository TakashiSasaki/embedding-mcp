import json
from pathlib import Path
import tempfile
import time
import unittest

import httpx

from contracts import Failure, encode_f32
import main
from storage import Storage


class _FakeWorker:
    version = "0.9.0-dev+local.test"


class _FakeScheduler:
    def __init__(self, storage):
        self.worker = _FakeWorker()
        self.storage = storage
        self.task = None


class SignedDownloadTests(unittest.TestCase):
    def setUp(self):
        self.key = b"k" * 32
        self.job_id = "a" * 32

    def test_sign_and_verify(self):
        exp = int(time.time()) + 120
        sig = main.sign_download(self.key, self.job_id, "f32_base64", exp)
        self.assertTrue(main.verify_download(self.key, self.job_id, "f32_base64", str(exp), sig))
        self.assertFalse(main.verify_download(self.key, "b" * 32, "f32_base64", str(exp), sig))
        self.assertFalse(main.verify_download(self.key, self.job_id, "float", str(exp), sig))
        self.assertFalse(main.verify_download(self.key, self.job_id, "f32_base64", str(exp - 200), sig))
        self.assertFalse(main.verify_download(self.key, self.job_id, "f32_base64", str(exp), "0" * 64))
        self.assertFalse(main.verify_download(self.key, self.job_id, "invalid", str(exp), sig))


class SignedDownloadAsyncTests(unittest.IsolatedAsyncioTestCase):
    async def test_storage_iter_and_http_download(self):
        key = b"k" * 32
        with tempfile.TemporaryDirectory() as tmp:
            store = Storage(Path(tmp) / "test.sqlite3", 3600)
            try:
                submitted = store.submit("job-key-1", "embeddinggemma2", {"v": 1}, ["alpha", "beta"], "f32_base64")
                job_id = submitted["job_id"]
                store.pick()
                vec0 = encode_f32([1.0, 0.0, 0.0])
                vec1 = encode_f32([0.0, 1.0, 0.0])
                store.finish_item(job_id, 0, {"embedding": vec0, "dimension": 3, "encoding": "f32_base64"})
                store.finish_item(job_id, 1, {"embedding": vec1, "dimension": 3, "encoding": "f32_base64"})
                store.finish_job(job_id, "completed")

                rows_b64 = list(store.iter_results(job_id))
                self.assertEqual([r["index"] for r in rows_b64], [0, 1])
                self.assertEqual(rows_b64[0]["encoding"], "f32_base64")

                rows_f = list(store.iter_results(job_id, "float"))
                self.assertEqual(rows_f[0]["encoding"], "float")
                self.assertEqual(rows_f[0]["embedding"], [1.0, 0.0, 0.0])

                with self.assertRaises(Failure):
                    list(store.iter_results("c" * 32))

                app = main.create_app(_FakeScheduler(store), port=18765, token=b"t" * 24, download_key=key)
                transport = httpx.ASGITransport(app=app)
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:18765") as client:
                    exp = int(time.time()) + 120
                    sig = main.sign_download(key, job_id, "f32_base64", exp)
                    resp = await client.get(f"/jobs/{job_id}/results.jsonl?exp={exp}&enc=f32_base64&sig={sig}")
                    self.assertEqual(resp.status_code, 200)
                    self.assertEqual(resp.headers["content-type"], "application/x-ndjson")
                    self.assertEqual(resp.headers["cache-control"], "no-store")
                    self.assertEqual(resp.headers["x-embedding-job-done"], "2")
                    self.assertEqual(resp.headers["x-embedding-job-total"], "2")
                    self.assertEqual(resp.headers["x-embedding-job-state"], "completed")
                    lines = [json.loads(line) for line in resp.text.splitlines()]
                    self.assertEqual([item["index"] for item in lines], [0, 1])

                    head = await client.head(f"/jobs/{job_id}/results.jsonl?exp={exp}&enc=f32_base64&sig={sig}")
                    self.assertEqual(head.status_code, 200)
                    self.assertEqual(head.headers["x-embedding-job-done"], "2")

                    bad = await client.get(f"/jobs/{job_id}/results.jsonl?exp={exp}&enc=f32_base64&sig={'0' * 64}")
                    self.assertEqual(bad.status_code, 403)

                    missing_job = "d" * 32
                    sig_missing = main.sign_download(key, missing_job, "f32_base64", exp)
                    missing = await client.get(f"/jobs/{missing_job}/results.jsonl?exp={exp}&enc=f32_base64&sig={sig_missing}")
                    self.assertEqual(missing.status_code, 404)

                    # Ensure /mcp remains bearer-protected.
                    mcp_unauth = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
                    self.assertEqual(mcp_unauth.status_code, 401)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
