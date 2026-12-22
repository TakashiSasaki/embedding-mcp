#!/usr/bin/env python3
"""
Verify numerical parity between PyTorch FP32 and llama.cpp GGUF F16
Author: Verification Suite
"""

import json
import math
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path("/data/cpu-embedding-experiments/main").resolve()
BENCH_DIR = ROOT / "benchmark-results" / "20261109-text-small"
assets = ROOT / ".assets"
ref_dir = assets / "ref-e5"
gguf_path = assets / "multilingual-e5-small-f16.gguf"
worker_bin = assets / "embedding-worker" / "current" / "llama-server"
if not worker_bin.exists():
    worker_bin = assets / "llama-b12110" / "llama-server"

# 1. Load PyTorch model & tokenizer
tokenizer = AutoTokenizer.from_pretrained(ref_dir, local_files_only=True)
model = AutoModel.from_pretrained(ref_dir, local_files_only=True).eval()

def embed_pytorch(text):
    tok = tokenizer(text, return_tensors="pt")
    input_ids = tok["input_ids"]
    mask = tok["attention_mask"]
    with torch.inference_mode():
        out = model(input_ids, attention_mask=mask)
        pooled = (out.last_hidden_state * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        emb = torch.nn.functional.normalize(pooled, p=2, dim=-1)[0].tolist()
    tokens = input_ids[0].tolist()
    return tokens, emb

# 2. Start llama-server
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]

args = [
    str(worker_bin), "-m", str(gguf_path), "--embedding", "--pooling", "mean",
    "-ngl", "0", "-np", "1", "-t", "2", "-tb", "2",
    "-c", "512", "-b", "512", "-ub", "512", "--host", "127.0.0.1", "--port", str(port),
    "--no-mmproj", "--log-verbosity", "0"
]
proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
url = f"http://127.0.0.1:{port}"

test_texts = [
    "query: 日本語の埋め込みと自然言語処理の評価",
    "query: Multilingual semantic search and dense retrieval benchmarks",
    "passage: 京都の寺院と歴史的建造物を巡る散策コース。",
]

def cosine(a, b):
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a))
    nb = math.sqrt(sum(x*x for x in b))
    return dot / (na * nb)

def max_abs_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))

results = []

try:
    deadline = time.time() + 30
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1) as r:
                if r.status == 200: break
        except Exception:
            time.sleep(0.1)
            
    for text in test_texts:
        pt_tokens, pt_vec = embed_pytorch(text)
        
        # llama tokenize
        req_tok = urllib.request.Request(f"{url}/tokenize", json.dumps({"content": text, "add_special": True}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req_tok) as resp:
            ll_tokens = json.load(resp).get("tokens", [])
            
        # llama embed
        req_emb = urllib.request.Request(f"{url}/v1/embeddings", json.dumps({"input": text}).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req_emb) as resp:
            ll_vec = json.load(resp)["data"][0]["embedding"]
            
        cos_sim = cosine(pt_vec, ll_vec)
        max_diff = max_abs_diff(pt_vec, ll_vec)
        tok_match = (pt_tokens == ll_tokens)
        
        results.append({
            "text": text,
            "token_count": len(pt_tokens),
            "tokens_identical": tok_match,
            "cosine_similarity": round(cos_sim, 8),
            "max_absolute_error": round(max_diff, 8),
            "pytorch_norm": round(math.sqrt(sum(x*x for x in pt_vec)), 8),
            "llamacpp_norm": round(math.sqrt(sum(x*x for x in ll_vec)), 8),
        })
        print(f"Text: '{text[:30]}...' -> Tokens identical? {tok_match}, Cosine Sim: {cos_sim:.8f}, Max Abs Err: {max_diff:.8f}")
finally:
    proc.terminate()
    proc.wait()

out_file = BENCH_DIR / "numerical_parity_result.json"
out_file.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
print(f"Saved numerical parity results to {out_file}")
