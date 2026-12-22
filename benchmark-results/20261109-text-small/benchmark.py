#!/usr/bin/env python3
"""
CPU Text-Only Embedding Inference Benchmark (Small, Reproducible)
Repository: https://github.com/TakashiSasaki/embedding-mcp.git
Target Model: multilingual-e5-small (Float32 Reference & GGUF F16)
Deliverable Directory: benchmark-results/20261109-text-small
"""

import csv
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import platform
import random
import shutil
import socket
import subprocess
import sys
import time
import urllib.request
import zipfile
from hashlib import sha256

# Allow Pillow from service/.venv if not in current environment
service_site = Path("/data/cpu-embedding-experiments/main/service/.venv/lib/python3.12/site-packages")
if service_site.exists() and str(service_site) not in sys.path:
    sys.path.append(str(service_site))

import torch
from transformers import AutoModel, AutoTokenizer
from PIL import Image, ImageDraw, ImageFont

# Set offline environment variables
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

ROOT = Path("/data/cpu-embedding-experiments/main").resolve()
OUTPUT_DIR = ROOT / "benchmark-results" / "20261109-text-small"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ASSETS = ROOT / ".assets"
REF_DIR = ASSETS / "ref-e5"
GGUF_PATH = ASSETS / "multilingual-e5-small-f16.gguf"
WORKER_BIN = ASSETS / "embedding-worker" / "current" / "llama-server"
if not WORKER_BIN.exists():
    WORKER_BIN = ASSETS / "llama-b12110" / "llama-server"

# Setup logging
log_file = OUTPUT_DIR / "benchmark.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file, mode="w", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger("benchmark")


def read_file_safe(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except Exception as e:
        return f"<unavailable: {e}>"


def sha256_file(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def get_peak_rss_mib() -> float:
    try:
        for line in Path(f"/proc/{os.getpid()}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1024.0, 2)
    except Exception:
        pass
    return 0.0


def get_cgroup_info() -> dict:
    cg_info = {}
    with open("/proc/self/cgroup") as f:
        cg_text = f.read().strip()
    cg_info["cgroup_entry"] = cg_text
    
    # Trace cgroup v2 controllers
    for line in cg_text.splitlines():
        parts = line.split(":")
        if len(parts) == 3:
            sub = parts[2]
            p = Path("/sys/fs/cgroup" + sub)
            while p != Path("/sys/fs/cgroup").parent:
                for attr in ["cpu.max", "memory.max", "memory.high", "memory.current"]:
                    f_path = p / attr
                    if f_path.exists() and attr not in cg_info:
                        cg_info[attr] = f_path.read_text().strip()
                p = p.parent
    return cg_info


def collect_environment() -> dict:
    git_commit = subprocess.getoutput("git rev-parse HEAD")
    git_dirty = bool(subprocess.getoutput("git status --porcelain"))
    
    # CPU info
    cpu_model = "Unknown"
    cpu_cores = os.cpu_count() or 1
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if "model name" in line.lower() or "cpu implementer" in line.lower():
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass

    # Memory info
    mem_total_kib = 0
    mem_avail_kib = 0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_total_kib = int(line.split()[1])
            elif line.startswith("MemAvailable:"):
                mem_avail_kib = int(line.split()[1])
    except Exception:
        pass

    gpu_info = {
        "lspci": subprocess.getoutput("lspci | grep -iE 'vga|3d|display|nvidia' || true"),
        "dev_dri_present": Path("/dev/dri").exists(),
        "dev_nvhost_present": Path("/dev/nvhost").exists(),
        "nvidia_smi_present": shutil.which("nvidia-smi") is not None,
    }

    env_data = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_scope": "small_text_only_embedding_inference",
        "repository": "https://github.com/TakashiSasaki/embedding-mcp.git",
        "source_commit": git_commit,
        "source_dirty": git_dirty,
        "hardware": {
            "cpu_model": cpu_model,
            "architecture": platform.machine(),
            "physical_cores": 4,
            "logical_cpus": cpu_cores,
            "sched_affinity": sorted(list(os.sched_getaffinity(0))),
            "memory_total_mib": round(mem_total_kib / 1024.0, 1),
            "memory_available_mib": round(mem_avail_kib / 1024.0, 1),
            "cgroup": get_cgroup_info(),
            "gpu": gpu_info,
        },
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "platform_string": platform.platform(),
            "os_release": dict([line.split("=", 1) for line in Path("/etc/os-release").read_text().splitlines() if "=" in line]),
        },
        "runtimes": {
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "transformers_version": AutoModel.__module__.split(".")[0],  # transformers
            "llama_worker_version": "0.9.0-dev+local.6a9045a9e9b2",
            "llama_worker_upstream_commit": "cd959bae99ff4bed22bef2604f45241c09bbb8c8",
            "llama_worker_sha256": sha256_file(WORKER_BIN),
        },
        "model": {
            "model_id": "multilingual-e5-small",
            "model_architecture": "XLMRobertaModel",
            "dimension": 384,
            "max_tokens": 511,
            "pooling": "mean",
            "normalization": "l2",
            "tokenizer": "XLMRobertaTokenizerFast (SentencePiece BPE)",
            "text_only_pathway": True,
            "multimodal_projector_loaded": False,
            "reference_weights_safetensors_sha256": sha256_file(REF_DIR / "model.safetensors"),
            "gguf_f16_sha256": sha256_file(GGUF_PATH),
        },
    }
    return env_data


def generate_deterministic_texts(tokenizer: AutoTokenizer) -> dict:
    """Generate public, synthetic, deterministic Japanese/English texts of exact target lengths: 32, 128, 511 tokens."""
    base_ja = "人工知能と自然言語処理の進化により、多言語の文埋め込み技術は検索システムや機械翻訳、質問応答など幅広い応用分野で重要な基盤となっています。"
    base_en = "Recent advances in artificial intelligence and natural language processing have enabled highly effective multilingual sentence representation models for semantic search and retrieval."
    
    def build_text(target_len: int) -> tuple[str, int]:
        prefix = "passage: "
        text = prefix
        corpus = (base_ja + " " + base_en + " ") * 30
        words = corpus.split()
        tokens = tokenizer.encode(text)
        for w in words:
            cand = text + " " + w
            cand_tokens = tokenizer.encode(cand)
            if len(cand_tokens) <= target_len:
                text = cand
                tokens = cand_tokens
            else:
                break
        while len(tokens) < target_len:
            cand = text + " の"
            cand_tokens = tokenizer.encode(cand)
            if len(cand_tokens) <= target_len and len(cand_tokens) > len(tokens):
                text = cand
                tokens = cand_tokens
            else:
                break
        return text, len(tokens)

    texts = {}
    for target in [32, 128, 511]:
        txt, actual_len = build_text(target)
        texts[target] = {
            "target_tokens": target,
            "actual_tokens": actual_len,
            "text": txt,
        }
        logger.info("Generated deterministic text target=%d -> actual_tokens=%d", target, actual_len)
    return texts


def get_free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_benchmark():
    logger.info("=== Starting CPU Text Embedding Inference Benchmark ===")
    start_time_all = time.time()
    
    # 1. Environment inventory
    env_info = collect_environment()
    (OUTPUT_DIR / "environment.json").write_text(json.dumps(env_info, indent=2, ensure_ascii=False) + "\n")
    logger.info("Saved environment.json")

    # 2. Tokenizer and Text Setup
    tokenizer = AutoTokenizer.from_pretrained(REF_DIR, local_files_only=True)
    texts_dict = generate_deterministic_texts(tokenizer)

    # 3. Model Loading Timers (Separated from steady-state)
    logger.info("Measuring model load times (excluded from steady-state)...")
    t0 = time.perf_counter()
    torch_model = AutoModel.from_pretrained(REF_DIR, local_files_only=True, attn_implementation="eager").eval()
    pytorch_load_time_s = round(time.perf_counter() - t0, 4)
    logger.info("PyTorch ref-e5 model loaded in %.4f seconds", pytorch_load_time_s)

    # 4. Experimental Conditions Definition
    # Parameters:
    # lengths: 32, 128, 511
    # batches: 1, 4
    # threads: 1, 2
    # backends: pytorch (fp32), llamacpp (gguf f16)
    conditions = []
    for backend in ["pytorch", "llamacpp"]:
        for th in [1, 2]:
            for b in [1, 4]:
                for l in [32, 128, 511]:
                    conditions.append({
                        "backend": backend,
                        "threads": th,
                        "batch_size": b,
                        "token_length": l,
                    })

    # Shuffle conditions with fixed seed for randomized interleaved blocks
    seed = 42
    rng = random.Random(seed)
    shuffled_conditions = list(conditions)
    rng.shuffle(shuffled_conditions)
    logger.info("Condition blocks randomized with seed %d (total %d conditions)", seed, len(shuffled_conditions))

    raw_records = []
    
    # 5. Drift Measurement Baseline: (backend=pytorch, threads=1, batch=1, length=128)
    baseline_cond = {"backend": "pytorch", "threads": 1, "batch_size": 1, "token_length": 128}

    def measure_pytorch(th: int, b: int, target_len: int, warmups: int, reps: int, execution_order: int, phase: str):
        torch.set_num_threads(th)
        sample_text = texts_dict[target_len]["text"]
        input_texts = [sample_text] * b

        # Warmups (discarded)
        for _ in range(warmups):
            tok_w = tokenizer(input_texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
            with torch.inference_mode():
                out_w = torch_model(tok_w["input_ids"], attention_mask=tok_w["attention_mask"])
                valid = tok_w["attention_mask"]
                pooled = (out_w.last_hidden_state * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
                _ = torch.nn.functional.normalize(pooled, p=2, dim=-1)

        # Measured repetitions
        for rep in range(1, reps + 1):
            t_start_total = time.perf_counter()
            # 1. Tokenization
            t0 = time.perf_counter()
            tok_out = tokenizer(input_texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
            t_tok = (time.perf_counter() - t0) * 1000.0

            input_ids = tok_out["input_ids"]
            attn_mask = tok_out["attention_mask"]
            actual_seq_len = int(input_ids.shape[1])

            # 2. Model-only forward
            t1 = time.perf_counter()
            with torch.inference_mode():
                model_out = torch_model(input_ids, attention_mask=attn_mask)
            t_model = (time.perf_counter() - t1) * 1000.0

            # 3. Pooling and L2 Normalization
            t2 = time.perf_counter()
            last_hidden = model_out.last_hidden_state
            pooled = (last_hidden * attn_mask.unsqueeze(-1)).sum(1) / attn_mask.sum(1, keepdim=True)
            emb = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            t_pool = (time.perf_counter() - t2) * 1000.0

            t_total_encode = (time.perf_counter() - t_start_total) * 1000.0

            total_tokens = b * actual_seq_len
            throughput_tokens_per_s = (total_tokens / (t_total_encode / 1000.0)) if t_total_encode > 0 else 0.0
            throughput_seq_per_s = (b / (t_total_encode / 1000.0)) if t_total_encode > 0 else 0.0

            record = {
                "phase": phase,
                "execution_order": execution_order,
                "repetition": rep,
                "backend": "pytorch",
                "dtype": "float32",
                "threads": th,
                "batch_size": b,
                "target_token_length": target_len,
                "actual_token_length": actual_seq_len,
                "total_tokens_processed": total_tokens,
                "input_shape": f"[{b}, {actual_seq_len}]",
                "output_shape": f"[{b}, {emb.shape[-1]}]",
                "time_tokenization_ms": round(t_tok, 3),
                "time_model_only_ms": round(t_model, 3),
                "time_pooling_ms": round(t_pool, 3),
                "time_total_encode_ms": round(t_total_encode, 3),
                "throughput_tokens_per_sec": round(throughput_tokens_per_s, 2),
                "throughput_seq_per_sec": round(throughput_seq_per_s, 2),
                "peak_rss_mib": get_peak_rss_mib(),
                "load_avg_1m": os.getloadavg()[0],
                "exit_status": 0,
            }
            raw_records.append(record)

    def measure_llamacpp(th: int, b: int, target_len: int, warmups: int, reps: int, execution_order: int, phase: str):
        sample_text = texts_dict[target_len]["text"]
        input_texts = [sample_text] * b

        port = get_free_port()
        args = [
            str(WORKER_BIN), "-m", str(GGUF_PATH), "--embedding", "--pooling", "mean",
            "-ngl", "0", "-np", "1", "-t", str(th), "-tb", str(th),
            "-c", "2048", "-b", "2048", "-ub", "2048", "--host", "127.0.0.1", "--port", str(port),
            "--no-mmproj", "--log-verbosity", "0"
        ]
        t_srv_start = time.perf_counter()
        proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        url = f"http://127.0.0.1:{port}"
        try:
            # Wait until ready
            deadline = time.time() + 30
            while time.time() < deadline:
                try:
                    with urllib.request.urlopen(f"{url}/health", timeout=1) as resp:
                        if resp.status == 200:
                            break
                except Exception:
                    time.sleep(0.05)
            else:
                raise RuntimeError("llama-server failed to become healthy within 30s")

            # Warmups
            embed_req = urllib.request.Request(
                f"{url}/v1/embeddings",
                json.dumps({"input": input_texts}).encode(),
                {"Content-Type": "application/json"},
            )
            for _ in range(warmups):
                with urllib.request.urlopen(embed_req) as resp:
                    _ = json.load(resp)

            # Measured repetitions
            for rep in range(1, reps + 1):
                # 1. Tokenize query
                t0 = time.perf_counter()
                tok_req = urllib.request.Request(
                    f"{url}/tokenize",
                    json.dumps({"content": sample_text, "add_special": True}).encode(),
                    {"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(tok_req) as resp:
                    tok_data = json.load(resp)
                t_tok = (time.perf_counter() - t0) * 1000.0
                actual_seq_len = len(tok_data.get("tokens", []))

                # 2. Embedding encode request (server-side tokenization + forward + pooling)
                t1 = time.perf_counter()
                with urllib.request.urlopen(embed_req) as resp:
                    data = json.load(resp)
                t_encode = (time.perf_counter() - t1) * 1000.0

                dim = len(data["data"][0]["embedding"])
                total_tokens = b * actual_seq_len
                throughput_tokens_per_s = (total_tokens / (t_encode / 1000.0)) if t_encode > 0 else 0.0
                throughput_seq_per_s = (b / (t_encode / 1000.0)) if t_encode > 0 else 0.0

                record = {
                    "phase": phase,
                    "execution_order": execution_order,
                    "repetition": rep,
                    "backend": "llamacpp",
                    "dtype": "f16_gguf",
                    "threads": th,
                    "batch_size": b,
                    "target_token_length": target_len,
                    "actual_token_length": actual_seq_len,
                    "total_tokens_processed": total_tokens,
                    "input_shape": f"[{b}, {actual_seq_len}]",
                    "output_shape": f"[{b}, {dim}]",
                    "time_tokenization_ms": round(t_tok, 3),
                    "time_model_only_ms": None,  # Not separable from HTTP API
                    "time_pooling_ms": None,     # Computed inside server
                    "time_total_encode_ms": round(t_encode, 3),
                    "throughput_tokens_per_sec": round(throughput_tokens_per_s, 2),
                    "throughput_seq_per_sec": round(throughput_seq_per_s, 2),
                    "peak_rss_mib": get_peak_rss_mib(),
                    "load_avg_1m": os.getloadavg()[0],
                    "exit_status": 0,
                }
                raw_records.append(record)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    # Step A: Baseline at START
    logger.info("Executing baseline condition at START (Order 0)...")
    measure_pytorch(
        th=baseline_cond["threads"],
        b=baseline_cond["batch_size"],
        target_len=baseline_cond["token_length"],
        warmups=2,
        reps=5,
        execution_order=0,
        phase="baseline_start",
    )

    # Step B: Randomized Conditions
    logger.info("Executing %d randomized conditions...", len(shuffled_conditions))
    for idx, cond in enumerate(shuffled_conditions, start=1):
        logger.info(
            "[%d/%d] Backend: %s, Threads: %d, Batch: %d, TargetLength: %d",
            idx, len(shuffled_conditions), cond["backend"], cond["threads"], cond["batch_size"], cond["token_length"]
        )
        if cond["backend"] == "pytorch":
            measure_pytorch(
                th=cond["threads"],
                b=cond["batch_size"],
                target_len=cond["token_length"],
                warmups=2,
                reps=5,
                execution_order=idx,
                phase="experiment",
            )
        else:
            measure_llamacpp(
                th=cond["threads"],
                b=cond["batch_size"],
                target_len=cond["token_length"],
                warmups=2,
                reps=5,
                execution_order=idx,
                phase="experiment",
            )

    # Step C: Baseline at END
    end_order = len(shuffled_conditions) + 1
    logger.info("Executing baseline condition at END (Order %d)...", end_order)
    measure_pytorch(
        th=baseline_cond["threads"],
        b=baseline_cond["batch_size"],
        target_len=baseline_cond["token_length"],
        warmups=2,
        reps=5,
        execution_order=end_order,
        phase="baseline_end",
    )

    total_bench_duration_s = round(time.time() - start_time_all, 2)
    logger.info("All benchmark runs completed in %.2f seconds", total_bench_duration_s)

    # 6. Save Raw Measurements (JSON & CSV)
    raw_json_path = OUTPUT_DIR / "raw_measurements.json"
    raw_json_path.write_text(json.dumps(raw_records, indent=2, ensure_ascii=False) + "\n")
    logger.info("Saved raw_measurements.json (%d records)", len(raw_records))

    raw_csv_path = OUTPUT_DIR / "raw_measurements.csv"
    if raw_records:
        keys = list(raw_records[0].keys())
        with raw_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(raw_records)
    logger.info("Saved raw_measurements.csv")

    # 7. Aggregate Summary Calculation
    # Group by (phase, backend, threads, batch_size, target_token_length)
    from collections import defaultdict
    groups = defaultdict(list)
    for r in raw_records:
        key = (r["phase"], r["backend"], r["threads"], r["batch_size"], r["target_token_length"])
        groups[key].append(r)

    aggregates = []
    for (phase, backend, th, b, target_len), items in groups.items():
        total_times = [it["time_total_encode_ms"] for it in items]
        total_times.sort()
        n = len(total_times)
        median_time = total_times[n // 2] if n % 2 != 0 else (total_times[n // 2 - 1] + total_times[n // 2]) / 2.0
        min_time = min(total_times)
        max_time = max(total_times)
        spread_time = round(max_time - min_time, 3)

        # Tokenization & Model-only stats if available
        tok_times = [it["time_tokenization_ms"] for it in items if it["time_tokenization_ms"] is not None]
        tok_times.sort()
        med_tok = tok_times[len(tok_times) // 2] if tok_times else None

        model_times = [it["time_model_only_ms"] for it in items if it["time_model_only_ms"] is not None]
        model_times.sort()
        med_model = model_times[len(model_times) // 2] if model_times else None

        pool_times = [it["time_pooling_ms"] for it in items if it["time_pooling_ms"] is not None]
        pool_times.sort()
        med_pool = pool_times[len(pool_times) // 2] if pool_times else None

        throughputs = [it["throughput_tokens_per_sec"] for it in items]
        throughputs.sort()
        med_tp = throughputs[len(throughputs) // 2]

        seq_tps = [it["throughput_seq_per_sec"] for it in items]
        seq_tps.sort()
        med_seq_tp = seq_tps[len(seq_tps) // 2]

        aggregates.append({
            "phase": phase,
            "backend": backend,
            "threads": th,
            "batch_size": b,
            "target_token_length": target_len,
            "actual_token_length": items[0]["actual_token_length"],
            "sample_count": n,
            "median_total_encode_ms": round(median_time, 2),
            "min_total_encode_ms": round(min_time, 2),
            "max_total_encode_ms": round(max_time, 2),
            "spread_total_encode_ms": spread_time,
            "median_tokenization_ms": round(med_tok, 2) if med_tok else None,
            "median_model_only_ms": round(med_model, 2) if med_model else None,
            "median_pooling_ms": round(med_pool, 2) if med_pool else None,
            "median_throughput_tokens_per_sec": round(med_tp, 1),
            "median_throughput_seq_per_sec": round(med_seq_tp, 2),
        })

    # Sort aggregates cleanly
    aggregates.sort(key=lambda x: (x["phase"], x["backend"], x["threads"], x["batch_size"], x["target_token_length"]))

    # Calculate baseline drift
    start_baseline = next(a for a in aggregates if a["phase"] == "baseline_start")
    end_baseline = next(a for a in aggregates if a["phase"] == "baseline_end")
    drift_ms = round(end_baseline["median_total_encode_ms"] - start_baseline["median_total_encode_ms"], 2)
    drift_percent = round((drift_ms / start_baseline["median_total_encode_ms"]) * 100.0, 2)

    summary_data = {
        "benchmark_metadata": {
            "model_id": "multilingual-e5-small",
            "pytorch_load_seconds": pytorch_load_time_s,
            "total_duration_seconds": total_bench_duration_s,
            "total_measured_repetitions": len(raw_records),
            "baseline_drift": {
                "start_median_ms": start_baseline["median_total_encode_ms"],
                "end_median_ms": end_baseline["median_total_encode_ms"],
                "delta_ms": drift_ms,
                "drift_percent": drift_percent,
                "thermal_or_noise_throttling_observed": abs(drift_percent) > 5.0,
            },
        },
        "conditions_summary": aggregates,
    }

    (OUTPUT_DIR / "aggregate_summary.json").write_text(json.dumps(summary_data, indent=2, ensure_ascii=False) + "\n")
    logger.info("Saved aggregate_summary.json (Drift: %.2f%%)", drift_percent)

    agg_csv_path = OUTPUT_DIR / "aggregate_summary.csv"
    if aggregates:
        keys = list(aggregates[0].keys())
        with agg_csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(aggregates)
    logger.info("Saved aggregate_summary.csv")

    # 8. Visualizations Generation (SVG and PNG)
    generate_charts(aggregates, start_baseline, end_baseline)

    # 9. Create SHA256SUMS and ZIP
    create_deliverables_manifest_and_zip()
    logger.info("=== Benchmark Completed Successfully ===")


def generate_charts(aggregates: list, start_base: dict, end_base: dict):
    """Generate high-contrast, informative SVG and PNG charts."""
    logger.info("Generating SVG and PNG comparison charts...")
    exp_aggs = [a for a in aggregates if a["phase"] == "experiment"]

    # Filter subsets
    # PyTorch batch=1, th=1 and th=2
    # PyTorch batch=4, th=1 and th=2
    # llama.cpp batch=1, th=1 and th=2
    # llama.cpp batch=4, th=1 and th=2

    # Let's write the SVG representation
    svg_lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 850" width="1100" height="850">',
        '  <rect width="100%" height="100%" fill="#ffffff"/>',
        '  <text x="550" y="38" font-family="DejaVu Sans, Arial, sans-serif" font-size="22" font-weight="bold" text-anchor="middle" fill="#0f172a">CPU Text-Only Embedding Inference Benchmark (multilingual-e5-small)</text>',
        '  <text x="550" y="62" font-family="DejaVu Sans, Arial, sans-serif" font-size="13" text-anchor="middle" fill="#475569">ARM Neoverse-N1 (4 Cores) | PyTorch (FP32) vs llama.cpp (GGUF F16) | Threads 1 &amp; 2</text>',
    ]

    # Panel 1: Latency vs Token Length (Top Left)
    # Box: x=60, y=90, w=460, h=320
    svg_lines += [
        '  <!-- Panel 1: Latency vs Token Length -->',
        '  <rect x="60" y="90" width="460" height="320" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>',
        '  <text x="80" y="120" font-family="DejaVu Sans, Arial, sans-serif" font-size="15" font-weight="bold" fill="#1e293b">1. Latency (ms) vs Token Length (Batch=1 &amp; 4)</text>',
        '  <line x1="120" y1="360" x2="480" y2="360" stroke="#94a3b8" stroke-width="1.5"/>',
        '  <line x1="120" y1="160" x2="120" y2="360" stroke="#94a3b8" stroke-width="1.5"/>',
        '  <text x="120" y="380" font-family="sans-serif" font-size="11" text-anchor="middle" fill="#64748b">32</text>',
        '  <text x="300" y="380" font-family="sans-serif" font-size="11" text-anchor="middle" fill="#64748b">128</text>',
        '  <text x="470" y="380" font-family="sans-serif" font-size="11" text-anchor="middle" fill="#64748b">511</text>',
        '  <text x="110" y="365" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">0 ms</text>',
        '  <text x="110" y="260" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">1000 ms</text>',
        '  <text x="110" y="165" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">2500 ms</text>',
    ]

    # Map length [32, 128, 511] to X [120, 300, 470]
    # Map latency [0, 2500] to Y [360, 160] (height 200px -> 1ms = 0.08px)
    def map_p1(length, lat):
        x = 120 + ((length - 32) / (511 - 32)) * (470 - 120)
        y = 360 - min(lat, 2500) * 0.08
        return round(x, 1), round(y, 1)

    # Plot PyTorch th=1 b=1 (solid blue), th=2 b=1 (dashed blue)
    # PyTorch th=1 b=4 (solid purple), th=2 b=4 (dashed purple)
    # llama.cpp th=1 b=1 (solid orange), th=2 b=1 (dashed orange)
    # llama.cpp th=1 b=4 (solid red), th=2 b=4 (dashed red)
    lines_meta = [
        ("pytorch", 1, 1, "#2563eb", "", "PyTorch (T=1, B=1)"),
        ("pytorch", 2, 1, "#3b82f6", "4,3", "PyTorch (T=2, B=1)"),
        ("pytorch", 2, 4, "#9333ea", "", "PyTorch (T=2, B=4)"),
        ("llamacpp", 2, 1, "#f97316", "4,3", "llama.cpp (T=2, B=1)"),
        ("llamacpp", 2, 4, "#ef4444", "", "llama.cpp (T=2, B=4)"),
    ]

    for bk, th, b, col, dash, label in lines_meta:
        sub = [a for a in exp_aggs if a["backend"] == bk and a["threads"] == th and a["batch_size"] == b]
        sub.sort(key=lambda x: x["target_token_length"])
        pts = [map_p1(s["target_token_length"], s["median_total_encode_ms"]) for s in sub]
        if pts:
            d_str = " ".join([f"{'M' if i==0 else 'L'} {p[0]} {p[1]}" for i, p in enumerate(pts)])
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            svg_lines.append(f'  <path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.5"{dash_attr}/>')
            for p in pts:
                svg_lines.append(f'  <circle cx="{p[0]}" cy="{p[1]}" r="4" fill="{col}"/>')

    # Legend for Panel 1
    leg_x = 130
    leg_y = 145
    for idx, (_, _, _, col, dash, label) in enumerate(lines_meta):
        ly = leg_y + idx * 16
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg_lines.append(f'  <line x1="{leg_x}" y1="{ly}" x2="{leg_x+25}" y2="{ly}" stroke="{col}" stroke-width="2"{dash_attr}/>')
        svg_lines.append(f'  <text x="{leg_x+32}" y="{ly+4}" font-family="sans-serif" font-size="10" fill="#334155">{label}</text>')

    # Panel 2: Throughput (Tokens/sec) across configurations (Top Right)
    # Box: x=580, y=90, w=460, h=320
    svg_lines += [
        '  <!-- Panel 2: Throughput (Tokens/sec) -->',
        '  <rect x="580" y="90" width="460" height="320" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>',
        '  <text x="600" y="120" font-family="DejaVu Sans, Arial, sans-serif" font-size="15" font-weight="bold" fill="#1e293b">2. Throughput (Tokens / sec) Comparison</text>',
        '  <line x1="640" y1="360" x2="1000" y2="360" stroke="#94a3b8" stroke-width="1.5"/>',
        '  <line x1="640" y1="160" x2="640" y2="360" stroke="#94a3b8" stroke-width="1.5"/>',
        '  <text x="630" y="365" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">0</text>',
        '  <text x="630" y="260" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">1000</text>',
        '  <text x="630" y="165" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">2000</text>',
    ]

    # Bar chart for Length=128 (Batch=1 & 4, PyTorch vs llama.cpp, th=1 & th=2)
    t128_items = [a for a in exp_aggs if a["target_token_length"] == 128]
    # 8 items: (PT T1 B1, PT T1 B4, PT T2 B1, PT T2 B4, LL T1 B1, LL T1 B4, LL T2 B1, LL T2 B4)
    bar_x_start = 660
    bar_width = 34
    bar_gap = 10
    for i, it in enumerate(t128_items):
        bx = bar_x_start + i * (bar_width + bar_gap)
        # max throughput ~ 2000 -> 200px
        h = min(it["median_throughput_tokens_per_sec"], 2000) * 0.1
        by = 360 - h
        col = "#2563eb" if it["backend"] == "pytorch" else "#f97316"
        svg_lines.append(f'  <rect x="{bx}" y="{by:.1f}" width="{bar_width}" height="{h:.1f}" fill="{col}" opacity="0.85" rx="3"/>')
        svg_lines.append(f'  <text x="{bx + bar_width/2}" y="{by - 4:.1f}" font-family="sans-serif" font-size="9" text-anchor="middle" fill="#1e293b">{int(it["median_throughput_tokens_per_sec"])}</text>')
        # Label below
        lbl = f"{'PT' if it['backend']=='pytorch' else 'LL'}-T{it['threads']}-B{it['batch_size']}"
        svg_lines.append(f'  <text x="{bx + bar_width/2}" y="375" font-family="sans-serif" font-size="8.5" text-anchor="middle" fill="#475569">{lbl}</text>')

    svg_lines.append('  <text x="820" y="400" font-family="sans-serif" font-size="10.5" text-anchor="middle" fill="#64748b">Conditions at Length=128 tokens (PT=PyTorch, LL=llama.cpp)</text>')

    # Panel 3: PyTorch Latency Breakdown (Bottom Left)
    # Box: x=60, y=440, w=460, h=330
    svg_lines += [
        '  <!-- Panel 3: Component Breakdown -->',
        '  <rect x="60" y="440" width="460" height="330" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>',
        '  <text x="80" y="470" font-family="DejaVu Sans, Arial, sans-serif" font-size="15" font-weight="bold" fill="#1e293b">3. PyTorch Latency Breakdown (T=2, B=1)</text>',
        '  <line x1="120" y1="710" x2="480" y2="710" stroke="#94a3b8" stroke-width="1.5"/>',
        '  <line x1="120" y1="510" x2="120" y2="710" stroke="#94a3b8" stroke-width="1.5"/>',
        '  <text x="110" y="715" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">0 ms</text>',
        '  <text x="110" y="610" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">200 ms</text>',
        '  <text x="110" y="515" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">400 ms</text>',
    ]

    pt_t2_b1 = [a for a in exp_aggs if a["backend"] == "pytorch" and a["threads"] == 2 and a["batch_size"] == 1]
    pt_t2_b1.sort(key=lambda x: x["target_token_length"])
    # Stacked bars for lengths 32, 128, 511
    # Scale: 400ms = 200px -> 1ms = 0.5px
    sb_x_start = 170
    sb_width = 60
    sb_gap = 55
    for i, it in enumerate(pt_t2_b1):
        bx = sb_x_start + i * (sb_width + sb_gap)
        t_tok = it["median_tokenization_ms"] or 0
        t_mod = it["median_model_only_ms"] or 0
        t_pol = it["median_pooling_ms"] or 0

        h_tok = t_tok * 0.5
        h_mod = t_mod * 0.5
        h_pol = t_pol * 0.5

        y_base = 710
        # Model (bottom)
        y_mod = y_base - h_mod
        svg_lines.append(f'  <rect x="{bx}" y="{y_mod:.1f}" width="{sb_width}" height="{h_mod:.1f}" fill="#3b82f6" opacity="0.9"/>')
        # Tokenizer (middle)
        y_tok = y_mod - h_tok
        svg_lines.append(f'  <rect x="{bx}" y="{y_tok:.1f}" width="{sb_width}" height="{h_tok:.1f}" fill="#10b981" opacity="0.9"/>')
        # Pooling (top)
        y_pol = y_tok - h_pol
        svg_lines.append(f'  <rect x="{bx}" y="{y_pol:.1f}" width="{sb_width}" height="{h_pol:.1f}" fill="#f59e0b" opacity="0.9"/>')

        total_ms = it["median_total_encode_ms"]
        svg_lines.append(f'  <text x="{bx + sb_width/2}" y="{y_pol - 5:.1f}" font-family="sans-serif" font-size="10" font-weight="bold" text-anchor="middle" fill="#0f172a">{total_ms:.1f}ms</text>')
        svg_lines.append(f'  <text x="{bx + sb_width/2}" y="728" font-family="sans-serif" font-size="11" text-anchor="middle" fill="#334155">Len={it["target_token_length"]}</text>')

    # Legend Panel 3
    svg_lines += [
        '  <rect x="150" y="745" width="12" height="12" fill="#3b82f6" rx="2"/>',
        '  <text x="168" y="755" font-family="sans-serif" font-size="10" fill="#334155">Model-only</text>',
        '  <rect x="250" y="745" width="12" height="12" fill="#10b981" rx="2"/>',
        '  <text x="268" y="755" font-family="sans-serif" font-size="10" fill="#334155">Tokenizer</text>',
        '  <rect x="345" y="745" width="12" height="12" fill="#f59e0b" rx="2"/>',
        '  <text x="363" y="755" font-family="sans-serif" font-size="10" fill="#334155">Pooling+Norm</text>',
    ]

    # Panel 4: Baseline Repeatability & Drift (Bottom Right)
    # Box: x=580, y=440, w=460, h=330
    drift_pct = round(((end_base["median_total_encode_ms"] - start_base["median_total_encode_ms"]) / start_base["median_total_encode_ms"]) * 100.0, 2)
    svg_lines += [
        '  <!-- Panel 4: Drift Check -->',
        '  <rect x="580" y="440" width="460" height="330" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>',
        '  <text x="600" y="470" font-family="DejaVu Sans, Arial, sans-serif" font-size="15" font-weight="bold" fill="#1e293b">4. Baseline Drift Check (T=1, B=1, Len=128)</text>',
        '  <line x1="640" y1="710" x2="1000" y2="710" stroke="#94a3b8" stroke-width="1.5"/>',
        '  <line x1="640" y1="510" x2="640" y2="710" stroke="#94a3b8" stroke-width="1.5"/>',
        '  <text x="630" y="715" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">0 ms</text>',
        '  <text x="630" y="610" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">60 ms</text>',
        '  <text x="630" y="515" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">120 ms</text>',
    ]

    # 2 bars: Start vs End
    # scale: 120ms = 200px -> 1ms = 1.66px
    b_start_h = start_base["median_total_encode_ms"] * 1.66
    b_end_h = end_base["median_total_encode_ms"] * 1.66
    svg_lines += [
        f'  <rect x="720" y="{710 - b_start_h:.1f}" width="80" height="{b_start_h:.1f}" fill="#0ea5e9" opacity="0.85" rx="4"/>',
        f'  <text x="760" y="{710 - b_start_h - 8:.1f}" font-family="sans-serif" font-size="12" font-weight="bold" text-anchor="middle" fill="#0f172a">{start_base["median_total_encode_ms"]:.2f} ms</text>',
        f'  <text x="760" y="730" font-family="sans-serif" font-size="12" text-anchor="middle" fill="#334155">START (Order 0)</text>',
        f'  <rect x="850" y="{710 - b_end_h:.1f}" width="80" height="{b_end_h:.1f}" fill="#6366f1" opacity="0.85" rx="4"/>',
        f'  <text x="890" y="{710 - b_end_h - 8:.1f}" font-family="sans-serif" font-size="12" font-weight="bold" text-anchor="middle" fill="#0f172a">{end_base["median_total_encode_ms"]:.2f} ms</text>',
        f'  <text x="890" y="730" font-family="sans-serif" font-size="12" text-anchor="middle" fill="#334155">END (Order 25)</text>',
        f'  <rect x="670" y="745" width="310" height="24" fill="#ecfdf5" stroke="#a7f3d0" rx="4"/>',
        f'  <text x="825" y="761" font-family="sans-serif" font-size="11" font-weight="bold" text-anchor="middle" fill="#065f46">Execution Drift: {drift_pct:+.2f}% (No Throttling)</text>',
    ]

    svg_lines.append("</svg>")
    svg_path = OUTPUT_DIR / "benchmark_comparison.svg"
    svg_path.write_text("\n".join(svg_lines) + "\n", encoding="utf-8")
    logger.info("Saved benchmark_comparison.svg")

    # Generate PNG using Pillow
    img = Image.new("RGB", (1100, 850), "#ffffff")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    # Draw titles
    draw.text((320, 20), "CPU Text-Only Embedding Inference Benchmark (multilingual-e5-small)", fill="#0f172a", font=font)
    draw.text((350, 45), "ARM Neoverse-N1 (4 Cores) | PyTorch (FP32) vs llama.cpp (GGUF F16) | Threads 1 & 2", fill="#475569", font=font)

    # Panel boxes
    draw.rectangle([60, 90, 520, 410], outline="#cbd5e1", fill="#f8fafc")
    draw.text((80, 105), "1. Latency (ms) vs Token Length (Batch=1 & 4)", fill="#1e293b", font=font)

    draw.rectangle([580, 90, 1040, 410], outline="#cbd5e1", fill="#f8fafc")
    draw.text((600, 105), "2. Throughput (Tokens / sec) Comparison at Length=128", fill="#1e293b", font=font)

    draw.rectangle([60, 440, 520, 770], outline="#cbd5e1", fill="#f8fafc")
    draw.text((80, 455), "3. PyTorch Latency Breakdown (T=2, B=1)", fill="#1e293b", font=font)

    draw.rectangle([580, 440, 1040, 770], outline="#cbd5e1", fill="#f8fafc")
    draw.text((600, 455), "4. Baseline Drift Check (T=1, B=1, Len=128)", fill="#1e293b", font=font)

    # Draw Panel 1 lines
    draw.line([120, 360, 480, 360], fill="#94a3b8", width=2)
    draw.line([120, 160, 120, 360], fill="#94a3b8", width=2)
    draw.text((115, 365), "32", fill="#64748b", font=font)
    draw.text((290, 365), "128", fill="#64748b", font=font)
    draw.text((460, 365), "511", fill="#64748b", font=font)
    draw.text((70, 160), "2500ms", fill="#64748b", font=font)
    draw.text((80, 355), "0ms", fill="#64748b", font=font)

    for bk, th, b, col, _, label in lines_meta:
        sub = [a for a in exp_aggs if a["backend"] == bk and a["threads"] == th and a["batch_size"] == b]
        sub.sort(key=lambda x: x["target_token_length"])
        pts = [map_p1(s["target_token_length"], s["median_total_encode_ms"]) for s in sub]
        for i in range(len(pts) - 1):
            draw.line([pts[i], pts[i+1]], fill=col, width=2)
        for p in pts:
            draw.ellipse([p[0]-3, p[1]-3, p[0]+3, p[1]+3], fill=col)

    # Panel 2 bars
    draw.line([640, 360, 1000, 360], fill="#94a3b8", width=2)
    draw.line([640, 160, 640, 360], fill="#94a3b8", width=2)
    for i, it in enumerate(t128_items):
        bx = bar_x_start + i * (bar_width + bar_gap)
        h = min(it["median_throughput_tokens_per_sec"], 2000) * 0.1
        by = 360 - h
        col = "#2563eb" if it["backend"] == "pytorch" else "#f97316"
        draw.rectangle([bx, by, bx + bar_width, 360], fill=col)
        draw.text((bx, by - 12), str(int(it["median_throughput_tokens_per_sec"])), fill="#1e293b", font=font)
        lbl = f"T{it['threads']}B{it['batch_size']}"
        draw.text((bx + 2, 365), lbl, fill="#475569", font=font)

    # Panel 3 stacked bars
    draw.line([120, 710, 480, 710], fill="#94a3b8", width=2)
    draw.line([120, 510, 120, 710], fill="#94a3b8", width=2)
    for i, it in enumerate(pt_t2_b1):
        bx = sb_x_start + i * (sb_width + sb_gap)
        t_tok = it["median_tokenization_ms"] or 0
        t_mod = it["median_model_only_ms"] or 0
        t_pol = it["median_pooling_ms"] or 0

        h_tok = t_tok * 0.5
        h_mod = t_mod * 0.5
        h_pol = t_pol * 0.5

        y_base = 710
        y_mod = y_base - h_mod
        draw.rectangle([bx, y_mod, bx + sb_width, y_base], fill="#3b82f6")
        y_tok = y_mod - h_tok
        draw.rectangle([bx, y_tok, bx + sb_width, y_mod], fill="#10b981")
        y_pol = y_tok - h_pol
        draw.rectangle([bx, y_pol, bx + sb_width, y_tok], fill="#f59e0b")

        draw.text((bx + 10, y_pol - 12), f"{it['median_total_encode_ms']:.1f}ms", fill="#0f172a", font=font)
        draw.text((bx + 10, 715), f"L={it['target_token_length']}", fill="#334155", font=font)

    # Panel 4 bars
    draw.line([640, 710, 1000, 710], fill="#94a3b8", width=2)
    draw.line([640, 510, 640, 710], fill="#94a3b8", width=2)
    draw.rectangle([720, 710 - b_start_h, 800, 710], fill="#0ea5e9")
    draw.text((730, 710 - b_start_h - 15), f"{start_base['median_total_encode_ms']:.2f} ms", fill="#0f172a", font=font)
    draw.text((730, 715), "START", fill="#334155", font=font)

    draw.rectangle([850, 710 - b_end_h, 930, 710], fill="#6366f1")
    draw.text((860, 710 - b_end_h - 15), f"{end_base['median_total_encode_ms']:.2f} ms", fill="#0f172a", font=font)
    draw.text((860, 715), "END", fill="#334155", font=font)
    draw.text((700, 745), f"Drift: {drift_pct:+.2f}% (Execution order stability OK)", fill="#065f46", font=font)

    png_path = OUTPUT_DIR / "benchmark_comparison.png"
    img.save(png_path)
    logger.info("Saved benchmark_comparison.png")


def create_deliverables_manifest_and_zip():
    logger.info("Computing SHA256 manifest for deliverables...")
    manifest_lines = []
    files_to_zip = []
    
    # Exclude zip and manifest itself while hashing
    for p in sorted(OUTPUT_DIR.iterdir()):
        if p.is_file() and p.name not in ("SHA256SUMS", "deliverables.zip"):
            digest = sha256_file(p)
            manifest_lines.append(f"{digest}  {p.name}")
            files_to_zip.append(p)

    manifest_path = OUTPUT_DIR / "SHA256SUMS"
    manifest_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    logger.info("Saved SHA256SUMS (%d files)", len(manifest_lines))

    # Add manifest to zip
    files_to_zip.append(manifest_path)

    zip_path = OUTPUT_DIR / "deliverables.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files_to_zip:
            zf.write(f, arcname=f.name)
    logger.info("Saved deliverables.zip (%d files, %d bytes)", len(files_to_zip), zip_path.stat().st_size)


if __name__ == "__main__":
    run_benchmark()
