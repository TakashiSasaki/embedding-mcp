#!/usr/bin/env python3
"""
Generate Corrected Long-Context Comparison Charts (SVG & PNG)
Author: TakashiSasaki/embedding-mcp Benchmark Suite
Repository: https://github.com/TakashiSasaki/embedding-mcp
Target Model: EmbeddingGemma 2 (GGUF Q8_0)
Outputs: long_context_comparison_corrected.svg, long_context_comparison_corrected.png
"""

import json
import sys
from pathlib import Path

# Repository-relative directory resolution
LONG_DIR = Path(__file__).resolve().parent
BENCH_DIR = LONG_DIR.parent
ROOT = BENCH_DIR.parents[1]
SERVICE_SITE = ROOT / "service" / ".venv" / "lib" / "python3.12" / "site-packages"
if SERVICE_SITE.exists() and str(SERVICE_SITE) not in sys.path:
    sys.path.insert(0, str(SERVICE_SITE))

from PIL import Image, ImageDraw, ImageFont

with open(LONG_DIR / "aggregate_summary.json", encoding="utf-8") as f:
    agg_file_data = json.load(f)
aggregates = agg_file_data["conditions_summary"]
aggregates.sort(key=lambda x: x["target_tokens"])


def generate_svg():
    svg_lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 640" width="1020" height="640">',
        '  <rect width="100%" height="100%" fill="#ffffff"/>',
        '  <text x="510" y="34" font-family="DejaVu Sans, Arial, sans-serif" font-size="18" font-weight="bold" text-anchor="middle" fill="#0f172a">EmbeddingGemma 2 Long-Context Scaling (Corrected Visualizations)</text>',
        '  <text x="510" y="54" font-family="DejaVu Sans, Arial, sans-serif" font-size="11.5" text-anchor="middle" fill="#475569">ARM Neoverse-N1 (4 Cores) | Threads=2 | Batch=1 | GGUF Q8_0 | Full 8,192 Token Forward</text>',
        
        '  <!-- Panel 1: Latency (Seconds) vs Sequence Length -->',
        '  <rect x="50" y="75" width="430" height="470" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>',
        '  <text x="70" y="102" font-family="DejaVu Sans, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="#1e293b">1. HTTP End-to-End Latency vs Token Length</text>',
        '  <text x="70" y="118" font-family="sans-serif" font-size="10" fill="#64748b">Original series (512-4096: 3 reps, 8192: 1 rep: 153.4s; Sep confirmation: 154.8s)</text>',
        '  <line x1="110" y1="480" x2="440" y2="480" stroke="#94a3b8" stroke-width="1.5"/>',
        '  <line x1="110" y1="150" x2="110" y2="480" stroke="#94a3b8" stroke-width="1.5"/>',
    ]

    def p1_y(s): return round(480 - min(s, 180) * 1.833, 1)

    for val in [0, 30, 60, 90, 120, 150, 180]:
        y_pos = p1_y(val)
        dash = ' stroke-dasharray="2,2"' if val > 0 else ""
        svg_lines.append(f'  <line x1="110" y1="{y_pos}" x2="440" y2="{y_pos}" stroke="#e2e8f0" stroke-width="1"{dash}/>')
        svg_lines.append(f'  <text x="102" y="{y_pos+4}" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">{val}s</text>')

    x_coords = {512: 150, 2048: 240, 4096: 330, 8192: 415}
    pts = []
    for it in aggregates:
        t = it["target_tokens"]
        s = it["median_forward_seconds"]
        x = x_coords[t]
        y = p1_y(s)
        pts.append((x, y, t, s, it))

    d_str = " ".join([f"{'M' if i==0 else 'L'} {p[0]} {p[1]}" for i, p in enumerate(pts)])
    svg_lines.append(f'  <path d="{d_str}" fill="none" stroke="#2563eb" stroke-width="2.5"/>')

    for x, y, t, s, it in pts:
        svg_lines.append(f'  <circle cx="{x}" cy="{y}" r="5" fill="#1d4ed8"/>')
        svg_lines.append(f'  <text x="{x}" y="{y - 8}" font-family="sans-serif" font-size="10.5" font-weight="bold" text-anchor="middle" fill="#0f172a">{s:.1f}s</text>')
        svg_lines.append(f'  <text x="{x}" y="498" font-family="sans-serif" font-size="10" text-anchor="middle" fill="#334155">{t}</text>')
        reps = it["sample_count"]
        reps_str = f"({reps} reps)" if reps > 1 else "(1 rep orig)"
        svg_lines.append(f'  <text x="{x}" y="512" font-family="sans-serif" font-size="9" text-anchor="middle" fill="#64748b">{reps_str}</text>')
        if reps > 1:
            y_min = p1_y(it["min_forward_ms"] / 1000.0)
            y_max = p1_y(it["max_forward_ms"] / 1000.0)
            svg_lines.append(f'  <line x1="{x}" y1="{y_min}" x2="{x}" y2="{y_max}" stroke="#1d4ed8" stroke-width="1.5"/>')
            svg_lines.append(f'  <line x1="{x-3}" y1="{y_min}" x2="{x+3}" y2="{y_min}" stroke="#1d4ed8" stroke-width="1.5"/>')
            svg_lines.append(f'  <line x1="{x-3}" y1="{y_max}" x2="{x+3}" y2="{y_max}" stroke="#1d4ed8" stroke-width="1.5"/>')

    svg_lines.append('  <text x="280" y="535" font-family="sans-serif" font-size="10" text-anchor="middle" fill="#475569">Sequence Length (Tokens)</text>')

    # Panel 2: Throughput
    def p2_y(tp): return round(480 - min(tp, 140) * 2.357, 1)

    svg_lines += [
        '  <!-- Panel 2: Throughput -->',
        '  <rect x="510" y="75" width="460" height="470" fill="#f8fafc" stroke="#cbd5e1" rx="6"/>',
        '  <text x="530" y="102" font-family="DejaVu Sans, Arial, sans-serif" font-size="13.5" font-weight="bold" fill="#1e293b">2. Throughput (Tokens / sec) Scaling</text>',
        '  <text x="530" y="118" font-family="sans-serif" font-size="10" fill="#64748b">Calculated from total processed tokens / end-to-end wall time</text>',
        '  <line x1="565" y1="480" x2="930" y2="480" stroke="#94a3b8" stroke-width="1.5"/>',
        '  <line x1="565" y1="150" x2="565" y2="480" stroke="#94a3b8" stroke-width="1.5"/>',
    ]

    for val in [0, 20, 40, 60, 80, 100, 120, 140]:
        y_pos = p2_y(val)
        dash = ' stroke-dasharray="2,2"' if val > 0 else ""
        svg_lines.append(f'  <line x1="565" y1="{y_pos}" x2="930" y2="{y_pos}" stroke="#e2e8f0" stroke-width="1"{dash}/>')
        svg_lines.append(f'  <text x="557" y="{y_pos+4}" font-family="sans-serif" font-size="10" text-anchor="end" fill="#64748b">{val}</text>')

    bar_width = 48
    for i, it in enumerate(aggregates):
        t = it["target_tokens"]
        tp = it["actual_tokens"] / (it["median_forward_ms"] / 1000.0)
        bx = 610 + i * 80
        by = p2_y(tp)
        bh = 480 - by
        svg_lines.append(f'  <rect x="{bx}" y="{by}" width="{bar_width}" height="{bh}" fill="#0ea5e9" opacity="0.85" rx="3"/>')
        svg_lines.append(f'  <text x="{bx + bar_width/2}" y="{by - 6}" font-family="sans-serif" font-size="10" font-weight="bold" text-anchor="middle" fill="#0f172a">{tp:.1f}</text>')
        svg_lines.append(f'  <text x="{bx + bar_width/2}" y="498" font-family="sans-serif" font-size="10" text-anchor="middle" fill="#334155">{t}</text>')
        reps = it["sample_count"]
        reps_str = f"({reps} reps)" if reps > 1 else "(1 rep)"
        svg_lines.append(f'  <text x="{bx + bar_width/2}" y="512" font-family="sans-serif" font-size="9" text-anchor="middle" fill="#64748b">{reps_str}</text>')

    svg_lines.append('  <text x="745" y="535" font-family="sans-serif" font-size="10" text-anchor="middle" fill="#475569">Sequence Length (Tokens)</text>')

    svg_lines += [
        '  <!-- Footnote -->',
        '  <text x="510" y="575" font-family="sans-serif" font-size="10" text-anchor="middle" fill="#475569">Original 8192 series: 153.4s, 53.4 tok/s (n=1). Separate confirmation: 154.8s, 52.9 tok/s (n=1).</text>',
        '  <text x="510" y="592" font-family="sans-serif" font-size="9.5" text-anchor="middle" fill="#64748b">Server peak memory (measured in separate verification, PID 523443): Peak VmRSS=1760.39 MiB, VmHWM=1760.39 MiB.</text>',
        '  <text x="510" y="608" font-family="sans-serif" font-size="9.5" text-anchor="middle" fill="#64748b">Caveats: 4 lengths cannot prove O(N) causal sliding-window scaling; increasing order confounds drift with length.</text>',
        '</svg>',
    ]

    out_svg = LONG_DIR / "long_context_comparison_corrected.svg"
    out_svg.write_text("\n".join(svg_lines) + "\n", encoding="utf-8")
    print(f"Saved {out_svg}")


def generate_png():
    img = Image.new("RGB", (1020, 640), "#ffffff")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    draw.text((280, 20), "EmbeddingGemma 2 Long-Context Scaling (Corrected Visualizations)", fill="#0f172a", font=font)
    draw.text((290, 45), "ARM Neoverse-N1 (4 Cores) | Threads=2 | Batch=1 | GGUF Q8_0 | Full 8,192 Token Forward", fill="#475569", font=font)

    draw.rectangle([50, 75, 480, 550], outline="#cbd5e1", fill="#f8fafc")
    draw.text((70, 95), "1. HTTP End-to-End Latency vs Token Length", fill="#1e293b", font=font)

    draw.rectangle([510, 75, 970, 550], outline="#cbd5e1", fill="#f8fafc")
    draw.text((530, 95), "2. Throughput (Tokens / sec) Scaling", fill="#1e293b", font=font)

    def p1_y(s): return round(480 - min(s, 180) * 1.833, 1)
    draw.line([110, 480, 440, 480], fill="#94a3b8", width=2)
    draw.line([110, 150, 110, 480], fill="#94a3b8", width=2)
    for val in [0, 30, 60, 90, 120, 150, 180]:
        draw.text((75, p1_y(val) - 5), f"{val}s", fill="#64748b", font=font)

    x_coords = {512: 150, 2048: 240, 4096: 330, 8192: 415}
    pts = []
    for it in aggregates:
        t = it["target_tokens"]
        s = it["median_forward_seconds"]
        x = x_coords[t]
        y = p1_y(s)
        pts.append((x, y, t, s))
        draw.text((x - 10, 485), str(t), fill="#334155", font=font)
        draw.text((x - 10, y - 15), f"{s:.1f}s", fill="#0f172a", font=font)

    for i in range(len(pts) - 1):
        draw.line([(pts[i][0], pts[i][1]), (pts[i+1][0], pts[i+1][1])], fill="#2563eb", width=2)
    for p in pts:
        draw.ellipse([p[0]-4, p[1]-4, p[0]+4, p[1]+4], fill="#1d4ed8")

    def p2_y(tp): return round(480 - min(tp, 140) * 2.357, 1)
    draw.line([565, 480, 930, 480], fill="#94a3b8", width=2)
    draw.line([565, 150, 565, 480], fill="#94a3b8", width=2)
    for val in [0, 20, 40, 60, 80, 100, 120, 140]:
        draw.text((530, p2_y(val) - 5), str(val), fill="#64748b", font=font)

    for i, it in enumerate(aggregates):
        t = it["target_tokens"]
        tp = it["actual_tokens"] / (it["median_forward_ms"] / 1000.0)
        bx = 610 + i * 80
        by = p2_y(tp)
        draw.rectangle([bx, by, bx + 48, 480], fill="#0ea5e9")
        draw.text((bx + 10, by - 12), f"{tp:.1f}", fill="#0f172a", font=font)
        draw.text((bx + 10, 485), str(t), fill="#334155", font=font)

    draw.text((80, 565), "Original 8192: 153.4s, 53.4 tok/s (n=1). Separate confirmation: 154.8s, 52.9 tok/s (n=1).", fill="#475569", font=font)
    draw.text((60, 582), "Server peak memory (measured in separate verification, PID 523443): Peak VmRSS=1760.39 MiB, VmHWM=1760.39 MiB.", fill="#64748b", font=font)
    draw.text((80, 599), "Caveats: 4 lengths cannot prove O(N) causal scaling; increasing order confounds drift with length.", fill="#64748b", font=font)

    out_png = LONG_DIR / "long_context_comparison_corrected.png"
    img.save(out_png)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    generate_svg()
    generate_png()
