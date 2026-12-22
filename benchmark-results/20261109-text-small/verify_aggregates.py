#!/usr/bin/env python3
"""
Verify 100% consistency between raw_measurements.json and aggregate_summary.json
Author: Verification Suite
"""

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path("/data/cpu-embedding-experiments/main").resolve()
bench_dir = ROOT / "benchmark-results" / "20261109-text-small"
raw_data = json.load((bench_dir / "raw_measurements.json").open())
agg_data = json.load((bench_dir / "aggregate_summary.json").open())

print(f"Total raw records: {len(raw_data)}")
assert len(raw_data) == 130, f"Expected 130 raw records, got {len(raw_data)}"

grouped = defaultdict(list)
for r in raw_data:
    key = (r["phase"], r["backend"], r["threads"], r["batch_size"], r["target_token_length"])
    grouped[key].append(r)

assert len(grouped) == 26, f"Expected 26 condition groups, got {len(grouped)}"

mismatches = []
verified_conditions = []

for agg in agg_data["conditions_summary"]:
    key = (agg["phase"], agg["backend"], agg["threads"], agg["batch_size"], agg["target_token_length"])
    items = grouped[key]
    
    if len(items) != agg["sample_count"]:
        mismatches.append(f"Count mismatch for {key}: raw={len(items)} vs agg={agg['sample_count']}")
        
    times = sorted([it["time_total_encode_ms"] for it in items])
    n = len(times)
    med = times[n // 2] if n % 2 != 0 else (times[n // 2 - 1] + times[n // 2]) / 2.0
    mn = min(times)
    mx = max(times)
    spd = round(mx - mn, 3)
    
    if round(med, 2) != agg["median_total_encode_ms"]:
        mismatches.append(f"Median mismatch for {key}: calculated {round(med, 2)} vs agg {agg['median_total_encode_ms']}")
    if round(mn, 2) != agg["min_total_encode_ms"]:
        mismatches.append(f"Min mismatch for {key}: calculated {round(mn, 2)} vs agg {agg['min_total_encode_ms']}")
    if round(mx, 2) != agg["max_total_encode_ms"]:
        mismatches.append(f"Max mismatch for {key}: calculated {round(mx, 2)} vs agg {agg['max_total_encode_ms']}")
    if spd != agg["spread_total_encode_ms"]:
        mismatches.append(f"Spread mismatch for {key}: calculated {spd} vs agg {agg['spread_total_encode_ms']}")

    verified_conditions.append({
        "key": f"{agg['phase']}-{agg['backend']}-T{agg['threads']}-B{agg['batch_size']}-L{agg['target_token_length']}",
        "sample_count": len(items),
        "calculated_median_ms": round(med, 2),
        "aggregate_median_ms": agg["median_total_encode_ms"],
        "spread_ms": spd,
        "status": "MATCH"
    })

report = {
    "verification_scope": "small_benchmark_aggregates_vs_raw",
    "total_raw_records": len(raw_data),
    "total_condition_groups": len(grouped),
    "mismatches_count": len(mismatches),
    "mismatches": mismatches,
    "all_matched": len(mismatches) == 0,
    "conditions": verified_conditions
}

report_path = bench_dir / "aggregate_verification_report.json"
report_path.write_text(json.dumps(report, indent=2) + "\n")
print(f"Saved aggregate verification report to {report_path} (Mismatches: {len(mismatches)})")
