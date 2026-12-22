#!/usr/bin/env python3
"""
Regenerate Corrected Comparison Charts for Small Benchmark (SVG & PNG)
Author: TakashiSasaki/embedding-mcp Benchmark Suite
Repository: https://github.com/TakashiSasaki/embedding-mcp
Target Model: multilingual-e5-small
Outputs: benchmark_comparison_corrected.svg, benchmark_comparison_corrected.png
"""

import json
import sys
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parents[1]
SERVICE_SITE = ROOT / "service" / ".venv" / "lib" / "python3.12" / "site-packages"
if SERVICE_SITE.exists() and str(SERVICE_SITE) not in sys.path:
    sys.path.insert(0, str(SERVICE_SITE))

from PIL import Image, ImageDraw, ImageFont

# Load aggregates and raw records
with open(BENCH_DIR / "aggregate_summary.json", encoding="utf-8") as f:
    agg_data = json.load(f)
aggregates = agg_data["conditions_summary"]
baseline_drift = agg_data["benchmark_metadata"]["baseline_drift"]

with open(BENCH_DIR / "raw_measurements.json", encoding="utf-8") as f:
    raw_records = json.load(f)

exp_aggs = [a for a in aggregates if a["phase"] == "experiment"]
start_base = next(a for a in aggregates if a["phase"] == "baseline_start")
end_base = next(a for a in aggregates if a["phase"] == "baseline_end")


def generate_svg():
    svg_lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 900" width="1140" height="900">',
        '  <rect width="100%" height="100%" fill="#ffffff"/>',
        '  <text x="570" y="34" font-family="DejaVu Sans, Arial, sans-serif" font-size="20" font-weight="bold" text-anchor="middle" fill="#0f172a">CPU Text-Only Embedding Benchmark (Corrected Visualizations)</text>',
        '  <text x="570" y="56" font-family="DejaVu Sans, Arial, sans-serif" font-size="12" text-anchor="middle" fill="#475569">multilingual-e5-small | ARM Neoverse-N1 (4 Cores) | PyTorch (FP32) vs llama.cpp (GGUF F16) | Threads 1 &amp; 2</text>',
    ]

    # Panel 1: Latency vs Token Length
    def p1_x(length):
        return round(120 + ((length - 32) / (511 - 32)) * 360, 1)

    def p1_y(lat):
        return round(380 - min(lat, 2500) * 0.096, 1)

    svg_lines += [
        '  <!-- Panel 1: Latency vs Token Length -->',
        '  <rect x="50" y="75" width="490" height="355" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>',
        '  <text x="70" y="102" font-family="DejaVu Sans, Arial, sans-serif" font-size="14" font-weight="bold" fill="#1e293b">1. Latency (ms) vs Actual Token Length (Consistent Linear Axes)</text>',
        '  <line x1="120" y1="380" x2="480" y2="380" stroke="#94a3b8" stroke-width="1.5"/>',
        '  <line x1="120" y1="140" x2="120" y2="380" stroke="#94a3b8" stroke-width="1.5"/>',
        f'  <line x1="{p1_x(32)}" y1="140" x2="{p1_x(32)}" y2="380" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="2,2"/>',
        f'  <line x1="{p1_x(128)}" y1="140" x2="{p1_x(128)}" y2="380" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="2,2"/>',
        f'  <line x1="{p1_x(511)}" y1="140" x2="{p1_x(511)}" y2="380" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="2,2"/>',
        f'  <text x="{p1_x(32)}" y="398" font-family="sans-serif" font-size="11" text-anchor="middle" fill="#475569">32</text>',
        f'  <text x="{p1_x(128)}" y="398" font-family="sans-serif" font-size="11" text-anchor="middle" fill="#475569">128</text>',
        f'  <text x="{p1_x(511)}" y="398" font-family="sans-serif" font-size="11" text-anchor="middle" fill="#475569">511</text>',
        '  <text x="300" y="415" font-family="sans-serif" font-size="10" text-anchor="middle" fill="#64748b">Input Sequence Token Length</text>',
    ]

    for lat in [0, 500, 1000, 1500, 2000, 2500]:
        y_pos = p1_y(lat)
        dash = ' stroke-dasharray="2,2"' if lat > 0 else ""
        svg_lines.append(f'  <line x1="120" y1="{y_pos}" x2="480" y2="{y_pos}" stroke="#e2e8f0" stroke-width="1"{dash}/>')
        svg_lines.append(f'  <text x="112" y="{y_pos+4}" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">{lat} ms</text>')

    lines_meta = [
        ("pytorch", 1, 1, "#2563eb", "", "PyTorch FP32 (T=1, B=1)"),
        ("pytorch", 2, 1, "#3b82f6", "4,3", "PyTorch FP32 (T=2, B=1)"),
        ("pytorch", 2, 4, "#9333ea", "", "PyTorch FP32 (T=2, B=4)"),
        ("llamacpp", 2, 1, "#f97316", "4,3", "llama.cpp GGUF F16 (T=2, B=1)"),
        ("llamacpp", 2, 4, "#ef4444", "", "llama.cpp GGUF F16 (T=2, B=4)"),
    ]

    for bk, th, b, col, dash, label in lines_meta:
        sub = [a for a in exp_aggs if a["backend"] == bk and a["threads"] == th and a["batch_size"] == b]
        sub.sort(key=lambda x: x["actual_token_length"])
        pts = [(p1_x(s["actual_token_length"]), p1_y(s["median_total_encode_ms"])) for s in sub]
        if pts:
            d_str = " ".join([f"{'M' if i==0 else 'L'} {p[0]} {p[1]}" for i, p in enumerate(pts)])
            dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
            svg_lines.append(f'  <path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.5"{dash_attr}/>')
            for i, p in enumerate(pts):
                svg_lines.append(f'  <circle cx="{p[0]}" cy="{p[1]}" r="4" fill="{col}"/>')
                item = sub[i]
                y_min = p1_y(item["min_total_encode_ms"])
                y_max = p1_y(item["max_total_encode_ms"])
                svg_lines.append(f'  <line x1="{p[0]}" y1="{y_min}" x2="{p[0]}" y2="{y_max}" stroke="{col}" stroke-width="1.5" opacity="0.7"/>')
                svg_lines.append(f'  <line x1="{p[0]-3}" y1="{y_min}" x2="{p[0]+3}" y2="{y_min}" stroke="{col}" stroke-width="1.5" opacity="0.7"/>')
                svg_lines.append(f'  <line x1="{p[0]-3}" y1="{y_max}" x2="{p[0]+3}" y2="{y_max}" stroke="{col}" stroke-width="1.5" opacity="0.7"/>')

    leg_x, leg_y = 125, 120
    for idx, (_, _, _, col, dash, label) in enumerate(lines_meta):
        ly = leg_y + idx * 16
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg_lines.append(f'  <line x1="{leg_x}" y1="{ly}" x2="{leg_x+22}" y2="{ly}" stroke="{col}" stroke-width="2.2"{dash_attr}/>')
        svg_lines.append(f'  <text x="{leg_x+28}" y="{ly+4}" font-family="sans-serif" font-size="9.5" fill="#334155">{label}</text>')

    # Panel 2: Throughput Tokens/sec
    def p2_y(tp):
        return round(380 - min(tp, 2500) * 0.096, 1)

    svg_lines += [
        '  <!-- Panel 2: Throughput -->',
        '  <rect x="560" y="75" width="530" height="355" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>',
        '  <text x="580" y="102" font-family="DejaVu Sans, Arial, sans-serif" font-size="14" font-weight="bold" fill="#1e293b">2. Throughput (Tokens/sec) at Length=128 (Unclipped 0-2500 scale)</text>',
        '  <line x1="620" y1="380" x2="1060" y2="380" stroke="#94a3b8" stroke-width="1.5"/>',
        '  <line x1="620" y1="140" x2="620" y2="380" stroke="#94a3b8" stroke-width="1.5"/>',
    ]

    for val in [0, 500, 1000, 1500, 2000, 2500]:
        y_pos = p2_y(val)
        dash = ' stroke-dasharray="2,2"' if val > 0 else ""
        svg_lines.append(f'  <line x1="620" y1="{y_pos}" x2="1060" y2="{y_pos}" stroke="#e2e8f0" stroke-width="1"{dash}/>')
        svg_lines.append(f'  <text x="612" y="{y_pos+4}" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">{val}</text>')

    t128_items = [a for a in exp_aggs if a["target_token_length"] == 128]
    t128_items.sort(key=lambda x: (x["backend"], x["threads"], x["batch_size"]))

    bar_x_start = 640
    bar_width = 40
    bar_gap = 12
    for i, it in enumerate(t128_items):
        bx = bar_x_start + i * (bar_width + bar_gap)
        tp = it["median_throughput_tokens_per_sec"]
        by = p2_y(tp)
        bh = 380 - by
        col = "#2563eb" if it["backend"] == "pytorch" else "#f97316"
        svg_lines.append(f'  <rect x="{bx}" y="{by}" width="{bar_width}" height="{bh}" fill="{col}" opacity="0.85" rx="3"/>')
        svg_lines.append(f'  <text x="{bx + bar_width/2}" y="{by - 5}" font-family="sans-serif" font-size="9" font-weight="bold" text-anchor="middle" fill="#0f172a">{tp:.1f}</text>')
        # Unambiguous labels: Backend + Threads + Batch
        lbl1 = f"{'PT' if it['backend']=='pytorch' else 'LL'}-T{it['threads']}"
        lbl2 = f"B{it['batch_size']}"
        svg_lines.append(f'  <text x="{bx + bar_width/2}" y="396" font-family="sans-serif" font-size="8.5" text-anchor="middle" fill="#334155">{lbl1}</text>')
        svg_lines.append(f'  <text x="{bx + bar_width/2}" y="408" font-family="sans-serif" font-size="8.5" text-anchor="middle" fill="#64748b">{lbl2}</text>')

    svg_lines.append('  <text x="850" y="422" font-family="sans-serif" font-size="10" text-anchor="middle" fill="#64748b">Legend: PT = PyTorch FP32, LL = llama.cpp GGUF F16</text>')

    # Panel 3: PyTorch Breakdown
    def p3_y(ms):
        return round(740 - ms * 0.5, 1)

    svg_lines += [
        '  <!-- Panel 3: PyTorch Breakdown -->',
        '  <rect x="50" y="445" width="490" height="355" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>',
        '  <text x="70" y="473" font-family="DejaVu Sans, Arial, sans-serif" font-size="14" font-weight="bold" fill="#1e293b">3. PyTorch In-Process Encode Breakdown (T=2, B=1)</text>',
        '  <text x="70" y="491" font-family="sans-serif" font-size="10.5" fill="#64748b">Tokenizer + Model Forward + Pooling (Measured in-process)</text>',
        '  <line x1="120" y1="740" x2="480" y2="740" stroke="#94a3b8" stroke-width="1.5"/>',
        '  <line x1="120" y1="540" x2="120" y2="740" stroke="#94a3b8" stroke-width="1.5"/>',
    ]

    for ms in [0, 100, 200, 300, 400]:
        y_pos = p3_y(ms)
        dash = ' stroke-dasharray="2,2"' if ms > 0 else ""
        svg_lines.append(f'  <line x1="120" y1="{y_pos}" x2="480" y2="{y_pos}" stroke="#e2e8f0" stroke-width="1"{dash}/>')
        svg_lines.append(f'  <text x="112" y="{y_pos+4}" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">{ms} ms</text>')

    pt_t2_b1 = [a for a in exp_aggs if a["backend"] == "pytorch" and a["threads"] == 2 and a["batch_size"] == 1]
    pt_t2_b1.sort(key=lambda x: x["actual_token_length"])

    sb_x_start = 160
    sb_width = 65
    sb_gap = 55
    for i, it in enumerate(pt_t2_b1):
        bx = sb_x_start + i * (sb_width + sb_gap)
        t_tok = it["median_tokenization_ms"] or 0
        t_mod = it["median_model_only_ms"] or 0
        t_pol = it["median_pooling_ms"] or 0

        h_mod = t_mod * 0.5
        h_tok = t_tok * 0.5
        h_pol = t_pol * 0.5

        y_base = 740
        y_mod = y_base - h_mod
        y_tok = y_mod - h_tok
        y_pol = y_tok - h_pol

        svg_lines.append(f'  <rect x="{bx}" y="{y_mod}" width="{sb_width}" height="{h_mod}" fill="#3b82f6" opacity="0.9"/>')
        svg_lines.append(f'  <rect x="{bx}" y="{y_tok}" width="{sb_width}" height="{h_tok}" fill="#10b981" opacity="0.9"/>')
        svg_lines.append(f'  <rect x="{bx}" y="{y_pol}" width="{sb_width}" height="{h_pol}" fill="#f59e0b" opacity="0.9"/>')

        total_ms = it["median_total_encode_ms"]
        svg_lines.append(f'  <text x="{bx + sb_width/2}" y="{y_pol - 6}" font-family="sans-serif" font-size="10" font-weight="bold" text-anchor="middle" fill="#0f172a">{total_ms:.1f} ms</text>')
        svg_lines.append(f'  <text x="{bx + sb_width/2}" y="756" font-family="sans-serif" font-size="10.5" text-anchor="middle" fill="#334155">Len={it["actual_token_length"]}</text>')

    svg_lines += [
        '  <rect x="150" y="770" width="12" height="12" fill="#3b82f6" rx="2"/>',
        '  <text x="168" y="780" font-family="sans-serif" font-size="10" fill="#334155">Model-only</text>',
        '  <rect x="250" y="770" width="12" height="12" fill="#10b981" rx="2"/>',
        '  <text x="268" y="780" font-family="sans-serif" font-size="10" fill="#334155">Tokenizer</text>',
        '  <rect x="345" y="770" width="12" height="12" fill="#f59e0b" rx="2"/>',
        '  <text x="363" y="780" font-family="sans-serif" font-size="10" fill="#334155">Pooling+Norm</text>',
    ]

    # Panel 4: Baseline Repeatability & Drift
    drift_ms = baseline_drift["delta_ms"]
    drift_pct = baseline_drift["drift_percent"]

    def p4_y(ms):
        return round(740 - ms * 1.6, 1)

    svg_lines += [
        '  <!-- Panel 4: Baseline Drift Check -->',
        '  <rect x="560" y="445" width="530" height="355" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>',
        '  <text x="580" y="473" font-family="DejaVu Sans, Arial, sans-serif" font-size="14" font-weight="bold" fill="#1e293b">4. Baseline Repeatability Check (PyTorch T=1, B=1, Len=128)</text>',
        '  <text x="580" y="491" font-family="sans-serif" font-size="10.5" fill="#64748b">Measured at Order 0 (START) vs Order 25 (END) across randomized run</text>',
        '  <line x1="620" y1="740" x2="1060" y2="740" stroke="#94a3b8" stroke-width="1.5"/>',
        '  <line x1="620" y1="540" x2="620" y2="740" stroke="#94a3b8" stroke-width="1.5"/>',
    ]

    for ms in [0, 30, 60, 90, 120]:
        y_pos = p4_y(ms)
        dash = ' stroke-dasharray="2,2"' if ms > 0 else ""
        svg_lines.append(f'  <line x1="620" y1="{y_pos}" x2="1060" y2="{y_pos}" stroke="#e2e8f0" stroke-width="1"{dash}/>')
        svg_lines.append(f'  <text x="612" y="{y_pos+4}" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">{ms} ms</text>')

    b_start_val = start_base["median_total_encode_ms"]
    b_end_val = end_base["median_total_encode_ms"]
    b_start_y = p4_y(b_start_val)
    b_end_y = p4_y(b_end_val)

    svg_lines += [
        f'  <rect x="720" y="{b_start_y}" width="90" height="{740 - b_start_y}" fill="#0ea5e9" opacity="0.85" rx="4"/>',
        f'  <text x="765" y="{b_start_y - 8}" font-family="sans-serif" font-size="11.5" font-weight="bold" text-anchor="middle" fill="#0f172a">{b_start_val:.2f} ms</text>',
        f'  <text x="765" y="756" font-family="sans-serif" font-size="11" text-anchor="middle" fill="#334155">START (Order 0)</text>',
        f'  <text x="765" y="770" font-family="sans-serif" font-size="9.5" text-anchor="middle" fill="#64748b">Spread: {start_base["spread_total_encode_ms"]:.2f} ms</text>',
        
        f'  <rect x="870" y="{b_end_y}" width="90" height="{740 - b_end_y}" fill="#6366f1" opacity="0.85" rx="4"/>',
        f'  <text x="915" y="{b_end_y - 8}" font-family="sans-serif" font-size="11.5" font-weight="bold" text-anchor="middle" fill="#0f172a">{b_end_val:.2f} ms</text>',
        f'  <text x="915" y="756" font-family="sans-serif" font-size="11" text-anchor="middle" fill="#334155">END (Order 25)</text>',
        f'  <text x="915" y="770" font-family="sans-serif" font-size="9.5" text-anchor="middle" fill="#64748b">Spread: {end_base["spread_total_encode_ms"]:.2f} ms</text>',
        
        f'  <rect x="670" y="780" width="360" height="22" fill="#f1f5f9" stroke="#cbd5e1" rx="4"/>',
        f'  <text x="850" y="795" font-family="sans-serif" font-size="10" font-weight="bold" text-anchor="middle" fill="#334155">Observed Drift: {drift_pct:+.2f}% ({drift_ms:+.2f} ms) | throttling not assessed</text>',
    ]

    svg_lines += [
        '  <!-- Footnote -->',
        '  <text x="570" y="855" font-family="sans-serif" font-size="10.5" text-anchor="middle" fill="#475569">Timing scopes: PyTorch = in-process Python encode (tokenization + model + pooling). llama.cpp = HTTP end-to-end encode.</text>',
        '  <text x="570" y="872" font-family="sans-serif" font-size="10" text-anchor="middle" fill="#64748b">Note: /tokenize probe via separate HTTP is an independent diagnostic probe, NOT an additive component of the /v1/embeddings encode path.</text>',
        '</svg>',
    ]

    out_svg = BENCH_DIR / "benchmark_comparison_corrected.svg"
    out_svg.write_text("\n".join(svg_lines) + "\n", encoding="utf-8")
    print(f"Saved {out_svg}")


def generate_png():
    img = Image.new("RGB", (1140, 900), "#ffffff")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    draw.text((370, 20), "CPU Text-Only Embedding Benchmark (Corrected Visualizations)", fill="#0f172a", font=font)
    draw.text((340, 45), "multilingual-e5-small | ARM Neoverse-N1 (4 Cores) | PyTorch (FP32) vs llama.cpp (GGUF F16)", fill="#475569", font=font)

    # Panel 1 Box
    draw.rectangle([50, 75, 540, 430], outline="#cbd5e1", fill="#f8fafc")
    draw.text((70, 95), "1. Latency (ms) vs Token Length (Consistent Linear Axes)", fill="#1e293b", font=font)

    # Panel 2 Box
    draw.rectangle([560, 75, 1090, 430], outline="#cbd5e1", fill="#f8fafc")
    draw.text((580, 95), "2. Throughput (Tokens/sec) at Length=128 (Unclipped 0-2500 scale)", fill="#1e293b", font=font)

    # Panel 3 Box
    draw.rectangle([50, 445, 540, 800], outline="#cbd5e1", fill="#f8fafc")
    draw.text((70, 465), "3. PyTorch In-Process Encode Breakdown (T=2, B=1)", fill="#1e293b", font=font)

    # Panel 4 Box
    draw.rectangle([560, 445, 1090, 800], outline="#cbd5e1", fill="#f8fafc")
    draw.text((580, 465), "4. Baseline Repeatability Check (PyTorch T=1, B=1, Len=128)", fill="#1e293b", font=font)

    # Panel 1
    def p1_x(length): return round(120 + ((length - 32) / (511 - 32)) * 360, 1)
    def p1_y(lat): return round(380 - min(lat, 2500) * 0.096, 1)

    draw.line([120, 380, 480, 380], fill="#94a3b8", width=2)
    draw.line([120, 140, 120, 380], fill="#94a3b8", width=2)
    for l in [32, 128, 511]:
        x = p1_x(l)
        draw.text((x - 8, 388), str(l), fill="#475569", font=font)
    for lat in [0, 500, 1000, 1500, 2000, 2500]:
        y = p1_y(lat)
        draw.text((70, y - 5), f"{lat}ms", fill="#64748b", font=font)

    lines_meta = [
        ("pytorch", 1, 1, "#2563eb", "PyTorch FP32 (T=1, B=1)"),
        ("pytorch", 2, 1, "#3b82f6", "PyTorch FP32 (T=2, B=1)"),
        ("pytorch", 2, 4, "#9333ea", "PyTorch FP32 (T=2, B=4)"),
        ("llamacpp", 2, 1, "#f97316", "llama.cpp GGUF F16 (T=2, B=1)"),
        ("llamacpp", 2, 4, "#ef4444", "llama.cpp GGUF F16 (T=2, B=4)"),
    ]
    for bk, th, b, col, label in lines_meta:
        sub = [a for a in exp_aggs if a["backend"] == bk and a["threads"] == th and a["batch_size"] == b]
        sub.sort(key=lambda x: x["actual_token_length"])
        pts = [(p1_x(s["actual_token_length"]), p1_y(s["median_total_encode_ms"])) for s in sub]
        for i in range(len(pts) - 1):
            draw.line([pts[i], pts[i+1]], fill=col, width=2)
        for p in pts:
            draw.ellipse([p[0]-3, p[1]-3, p[0]+3, p[1]+3], fill=col)

    # Panel 1 Legend
    for idx, (_, _, _, col, label) in enumerate(lines_meta):
        ly = 120 + idx * 16
        draw.line([125, ly + 5, 145, ly + 5], fill=col, width=2)
        draw.text((150, ly), label, fill="#334155", font=font)

    # Panel 2
    def p2_y(tp): return round(380 - min(tp, 2500) * 0.096, 1)
    draw.line([620, 380, 1060, 380], fill="#94a3b8", width=2)
    draw.line([620, 140, 620, 380], fill="#94a3b8", width=2)
    for tp in [0, 500, 1000, 1500, 2000, 2500]:
        draw.text((580, p2_y(tp) - 5), str(tp), fill="#64748b", font=font)

    t128_items = [a for a in exp_aggs if a["target_token_length"] == 128]
    t128_items.sort(key=lambda x: (x["backend"], x["threads"], x["batch_size"]))
    bx_start, bw, bgap = 640, 40, 12
    for i, it in enumerate(t128_items):
        bx = bx_start + i * (bw + bgap)
        by = p2_y(it["median_throughput_tokens_per_sec"])
        col = "#2563eb" if it["backend"] == "pytorch" else "#f97316"
        draw.rectangle([bx, by, bx + bw, 380], fill=col)
        draw.text((bx + 2, by - 12), f"{int(it['median_throughput_tokens_per_sec'])}", fill="#0f172a", font=font)
        # Clear unambiguous labels: PT-T1-B1, LL-T2-B4 etc.
        lbl1 = f"{'PT' if it['backend']=='pytorch' else 'LL'}-T{it['threads']}"
        lbl2 = f"B{it['batch_size']}"
        draw.text((bx + 2, 385), lbl1, fill="#334155", font=font)
        draw.text((bx + 8, 397), lbl2, fill="#64748b", font=font)

    # Panel 2 Legend
    draw.rectangle([650, 115, 665, 127], fill="#2563eb")
    draw.text((672, 116), "PT: PyTorch FP32", fill="#334155", font=font)
    draw.rectangle([780, 115, 795, 127], fill="#f97316")
    draw.text((802, 116), "LL: llama.cpp GGUF F16", fill="#334155", font=font)

    # Panel 3
    def p3_y(ms): return round(740 - ms * 0.5, 1)
    draw.line([120, 740, 480, 740], fill="#94a3b8", width=2)
    draw.line([120, 540, 120, 740], fill="#94a3b8", width=2)
    for ms in [0, 100, 200, 300, 400]:
        draw.text((75, p3_y(ms) - 5), f"{ms}ms", fill="#64748b", font=font)

    pt_t2_b1 = [a for a in exp_aggs if a["backend"] == "pytorch" and a["threads"] == 2 and a["batch_size"] == 1]
    pt_t2_b1.sort(key=lambda x: x["actual_token_length"])
    sb_start, sbw, sbg = 160, 65, 55
    for i, it in enumerate(pt_t2_b1):
        bx = sb_start + i * (sbw + sbg)
        h_mod = (it["median_model_only_ms"] or 0) * 0.5
        h_tok = (it["median_tokenization_ms"] or 0) * 0.5
        h_pol = (it["median_pooling_ms"] or 0) * 0.5
        y_mod = 740 - h_mod
        y_tok = y_mod - h_tok
        y_pol = y_tok - h_pol
        draw.rectangle([bx, y_mod, bx + sbw, 740], fill="#3b82f6")
        draw.rectangle([bx, y_tok, bx + sbw, y_mod], fill="#10b981")
        draw.rectangle([bx, y_pol, bx + sbw, y_tok], fill="#f59e0b")
        draw.text((bx + 10, y_pol - 12), f"{it['median_total_encode_ms']:.1f}ms", fill="#0f172a", font=font)
        draw.text((bx + 10, 745), f"L={it['actual_token_length']}", fill="#334155", font=font)

    # Panel 3 Legend
    draw.rectangle([150, 770, 162, 782], fill="#3b82f6")
    draw.text((168, 771), "Model-only", fill="#334155", font=font)
    draw.rectangle([250, 770, 262, 782], fill="#10b981")
    draw.text((268, 771), "Tokenizer", fill="#334155", font=font)
    draw.rectangle([345, 770, 357, 782], fill="#f59e0b")
    draw.text((363, 771), "Pooling+Norm", fill="#334155", font=font)

    # Panel 4
    def p4_y(ms): return round(740 - ms * 1.6, 1)
    draw.line([620, 740, 1060, 740], fill="#94a3b8", width=2)
    draw.line([620, 540, 620, 740], fill="#94a3b8", width=2)
    for ms in [0, 30, 60, 90, 120]:
        draw.text((580, p4_y(ms) - 5), f"{ms}ms", fill="#64748b", font=font)
    draw.rectangle([720, p4_y(start_base["median_total_encode_ms"]), 810, 740], fill="#0ea5e9")
    draw.text((735, p4_y(start_base["median_total_encode_ms"]) - 12), f"{start_base['median_total_encode_ms']:.1f}ms", fill="#0f172a", font=font)
    draw.text((735, 745), "START", fill="#334155", font=font)

    draw.rectangle([870, p4_y(end_base["median_total_encode_ms"]), 960, 740], fill="#6366f1")
    draw.text((885, p4_y(end_base["median_total_encode_ms"]) - 12), f"{end_base['median_total_encode_ms']:.1f}ms", fill="#0f172a", font=font)
    draw.text((885, 745), "END", fill="#334155", font=font)

    # Specific requirement: label Panel 4 with "throttling not assessed"
    draw.text((680, 775), f"Observed Drift: {baseline_drift['drift_percent']:+.2f}% | throttling not assessed", fill="#334155", font=font)

    # Footnote
    draw.text((150, 850), "Timing scopes: PyTorch = in-process Python encode. llama.cpp = HTTP end-to-end encode.", fill="#475569", font=font)
    draw.text((120, 868), "Note: /tokenize probe via separate HTTP is an independent diagnostic probe, NOT an additive component of encode.", fill="#64748b", font=font)

    out_png = BENCH_DIR / "benchmark_comparison_corrected.png"
    img.save(out_png)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    generate_svg()
    generate_png()
