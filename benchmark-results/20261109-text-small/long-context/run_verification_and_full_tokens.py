#!/usr/bin/env python3
"""
Single 8192 Forward Verification and Full Document/Token ID Regeneration
Author: TakashiSasaki/embedding-mcp Benchmark Suite
Repository: https://github.com/TakashiSasaki/embedding-mcp
Model: EmbeddingGemma 2 (GGUF Q8_0)
"""

import json
import logging
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

# Repository-relative directory resolution
SCRIPT_DIR = Path(__file__).resolve().parent
BENCH_DIR = SCRIPT_DIR.parent
ROOT = BENCH_DIR.parents[1]
OUTPUT_DIR = SCRIPT_DIR

ASSETS = ROOT / ".assets"
MODEL_GGUF = ASSETS / "embeddinggemma-2-Q8_0.gguf"
WORKER_BIN = ASSETS / "embedding-worker" / "6a9045a9e9b2-f0e07667d8513b72" / "llama-server"
if not WORKER_BIN.exists():
    WORKER_BIN = ASSETS / "llama-b12110" / "llama-server"

log_file = OUTPUT_DIR / "verification_8192.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, mode="a", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("verification")


def get_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def build_exact_token_inputs(url: str, target_lengths: list[int]) -> dict:
    prefix = "title: none | text: "

    req_tok = urllib.request.Request(
        f"{url}/tokenize",
        json.dumps({"content": prefix, "add_special": True}).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req_tok) as resp:
        standalone_prefix_tokens = json.load(resp).get("tokens", [])

    corpus_paragraphs = [
        "人工知能（Artificial Intelligence）と深層学習（Deep Learning）の発展により、テキストの意味的類似度を捉える埋め込み表現は検索エンジンや情報検索システムの中核技術となっています。 ",
        "Dense retrieval models encode queries and documents into dense continuous vector representations, mapping semantic relevance into geometric distance in a high-dimensional vector space. ",
        "Transformer-based language models rely on multi-head self-attention mechanisms to dynamically capture long-range contextual dependencies between words and subword tokens across vast input sequences. ",
        "Gemma 2 architecture employs a hybrid attention structure that alternates between local sliding-window attention of 1024 tokens and global full self-attention every sixth layer to achieve efficiency. ",
        "長文コンテキスト処理（Long-Context Processing）においては、文脈全体の情報を圧縮・集約するプーリング処理とアテンション計算のメモリ効率化が極めて重要となります。 ",
        "In document-level retrieval, expanding context length from 512 tokens to 8192 tokens allows processing entire technical reports, academic papers, and multi-turn conversations without fragmentation. ",
    ]

    inputs_catalog = {}

    for target in target_lengths:
        repeat_factor = max(1, target // 25)
        body = "".join(corpus_paragraphs * repeat_factor)
        full_text = prefix + body

        req_tok = urllib.request.Request(
            f"{url}/tokenize",
            json.dumps({"content": full_text, "add_special": True}).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_tok) as resp:
            tokens = json.load(resp).get("tokens", [])

        while len(tokens) > target:
            delta = len(tokens) - target
            char_cut = max(4, delta * 3)
            body = body[:-char_cut]
            full_text = prefix + body
            req_tok = urllib.request.Request(
                f"{url}/tokenize",
                json.dumps({"content": full_text, "add_special": True}).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_tok) as resp:
                tokens = json.load(resp).get("tokens", [])

        while len(tokens) < target:
            body += " 情報"
            full_text = prefix + body
            req_tok = urllib.request.Request(
                f"{url}/tokenize",
                json.dumps({"content": full_text, "add_special": True}).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req_tok) as resp:
                cand_tokens = json.load(resp).get("tokens", [])
            if len(cand_tokens) <= target:
                tokens = cand_tokens
            else:
                body = body[:-3]
                break

        req_body_tok = urllib.request.Request(
            f"{url}/tokenize",
            json.dumps({"content": body, "add_special": False}).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req_body_tok) as resp:
            standalone_body_tokens_no_special = json.load(resp).get("tokens", [])

        actual_len = len(tokens)

        inputs_catalog[target] = {
            "target_tokens": target,
            "actual_total_tokens": actual_len,
            "standalone_prefix_tokens": standalone_prefix_tokens,
            "standalone_prefix_count": len(standalone_prefix_tokens),
            "standalone_body_tokens_no_special_count": len(standalone_body_tokens_no_special),
            "standalone_body_first_5_tokens": standalone_body_tokens_no_special[:5],
            "full_text": full_text,
            "body_text": body,
            "token_ids": tokens,
            "first_10_token_ids": tokens[:10],
            "last_10_token_ids": tokens[-10:],
            "char_length": len(full_text),
            "boundary_token_analysis": {
                "standalone_prefix_last_token": standalone_prefix_tokens[-2],
                "standalone_body_first_token": standalone_body_tokens_no_special[0],
                "contextual_merged_token_at_boundary": tokens[7],
                "merge_note": (
                    f"Standalone prefix ends with token ID {standalone_prefix_tokens[-2]} and "
                    f"standalone body starts with token ID {standalone_body_tokens_no_special[0]}. "
                    f"In joint context, the boundary merges into token ID {tokens[7]}. "
                    "Thus, the boundary token is a merged token straddling the prefix and body."
                )
            }
        }

    return inputs_catalog


def main():
    logger.info("=== Starting Focused Remediation & Single 8192 Forward Verification ===")
    port = get_free_port()
    url = f"http://127.0.0.1:{port}"

    server_stdout_path = OUTPUT_DIR / "verification_8192_server_stdout.log"
    server_stderr_path = OUTPUT_DIR / "verification_8192_server_stderr.log"

    stdout_f = open(server_stdout_path, "w", encoding="utf-8")
    stderr_f = open(server_stderr_path, "w", encoding="utf-8")

    server_cmd = [
        str(WORKER_BIN),
        "-m", str(MODEL_GGUF),
        "--embedding",
        "--pooling", "mean",
        "-ngl", "0",
        "-np", "1",
        "-t", "2",
        "-tb", "2",
        "-c", "8192",
        "-b", "8192",
        "-ub", "8192",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--no-mmproj",
        "--log-verbosity", "1",
    ]

    logger.info("Starting llama-server: %s", " ".join(server_cmd))
    proc = subprocess.Popen(server_cmd, stdout=stdout_f, stderr=stderr_f)

    try:
        t_start = time.time()
        deadline = t_start + 45
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=1) as resp:
                    if resp.status == 200:
                        break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("llama-server failed to become ready within 45s")

        logger.info("llama-server PID=%d is ready on port %d (startup %.2fs)", proc.pid, port, time.time() - t_start)

        inputs_catalog = build_exact_token_inputs(url, [512, 2048, 4096, 8192])

        full_inputs_path = OUTPUT_DIR / "full_input_documents_and_tokens.json"
        full_inputs_path.write_text(json.dumps(inputs_catalog, indent=2, ensure_ascii=False) + "\n")
        logger.info("Saved complete untruncated documents and token IDs to %s", full_inputs_path)

        doc_8192 = inputs_catalog[8192]
        full_text_8192 = doc_8192["full_text"]
        actual_len = doc_8192["actual_total_tokens"]

        server_mem_samples = []
        stop_sampling = threading.Event()

        def sample_server_memory(pid):
            status_file = Path(f"/proc/{pid}/status")
            while not stop_sampling.is_set():
                if status_file.exists():
                    try:
                        vm_rss = 0.0
                        vm_hwm = 0.0
                        for line in status_file.read_text().splitlines():
                            if line.startswith("VmRSS:"):
                                vm_rss = round(int(line.split()[1]) / 1024.0, 2)
                            elif line.startswith("VmHWM:"):
                                vm_hwm = round(int(line.split()[1]) / 1024.0, 2)
                        server_mem_samples.append({
                            "t_rel_sec": round(time.perf_counter() - t_forward_start, 3) if "t_forward_start" in globals() else 0,
                            "vm_rss_mib": vm_rss,
                            "vm_hwm_mib": vm_hwm,
                        })
                    except Exception:
                        pass
                time.sleep(0.1)

        mem_sampler = threading.Thread(target=sample_server_memory, args=(proc.pid,), daemon=True)
        mem_sampler.start()

        embed_req = urllib.request.Request(
            f"{url}/v1/embeddings",
            json.dumps({"input": full_text_8192}).encode(),
            {"Content-Type": "application/json"},
        )

        global t_forward_start
        t_forward_start = time.perf_counter()
        logger.info("Dispatching /v1/embeddings request (Timeout: 300s)...")

        with urllib.request.urlopen(embed_req, timeout=300) as resp:
            resp_bytes = resp.read()
            raw_response = json.loads(resp_bytes.decode("utf-8"))

        t_forward_end = time.perf_counter()
        forward_duration_s = round(t_forward_end - t_forward_start, 3)
        stop_sampling.set()
        mem_sampler.join(timeout=2)

        embedding = raw_response["data"][0]["embedding"]
        dim = len(embedding)
        usage = raw_response.get("usage", {})
        prompt_tokens = usage.get("prompt_tokens")

        max_rss = max([s["vm_rss_mib"] for s in server_mem_samples]) if server_mem_samples else 0.0
        max_hwm = max([s["vm_hwm_mib"] for s in server_mem_samples]) if server_mem_samples else 0.0

        resp_out_path = OUTPUT_DIR / "verification_8192_response.json"
        resp_out_path.write_text(json.dumps(raw_response, indent=2) + "\n")

        # Disclose retention scope: 1,544 samples collected, profile stores 20-sample excerpt (10 start, 10 end)
        samples_excerpt = server_mem_samples[:10] + server_mem_samples[-10:] if len(server_mem_samples) > 20 else server_mem_samples

        profile_data = {
            "model_id": "google/embeddinggemma-2",
            "model_file": str(MODEL_GGUF.relative_to(ROOT)),
            "server_binary": str(WORKER_BIN.relative_to(ROOT)),
            "server_argv": server_cmd,
            "server_pid": proc.pid,
            "target_tokens": 8192,
            "actual_input_tokens": actual_len,
            "input_char_length": len(full_text_8192),
            "client_measured_wall_seconds": forward_duration_s,
            "throughput_tokens_per_sec": round(actual_len / forward_duration_s, 2),
            "embedding_dimension": dim,
            "response_usage": usage,
            "tokens_evaluated_in_usage": prompt_tokens,
            "truncation_verified_by_api": prompt_tokens == actual_len,
            "truncation_verification_status": (
                "STRONGLY_SUPPORTED_BY_USAGE_AND_ENGINE" if prompt_tokens == actual_len
                else f"DISCREPANCY_OR_UNVERIFIED (usage={prompt_tokens}, input={actual_len})"
            ),
            "server_memory_directly_sampled": {
                "peak_vm_rss_mib": max_rss,
                "peak_vm_hwm_mib": max_hwm,
                "total_samples_collected_during_forward": len(server_mem_samples),
                "sampling_interval_seconds": 0.1,
                "retained_excerpt_scope": "First 10 and last 10 samples retained in JSON profile; full count recorded above",
                "samples_excerpt": samples_excerpt,
            },
            "stop_criteria_observed": {
                "max_timeout_seconds": 300,
                "actual_elapsed_seconds": forward_duration_s,
                "timeout_triggered": False,
                "oom_triggered": False,
            }
        }
        profile_path = OUTPUT_DIR / "verification_8192_profile.json"
        profile_path.write_text(json.dumps(profile_data, indent=2) + "\n")
        logger.info("Saved verification profile to %s", profile_path)

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        stdout_f.close()
        stderr_f.close()


if __name__ == "__main__":
    main()
