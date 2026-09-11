"""Summarize complete multi-host mu sweeps using per-step slowest-rank time."""
import argparse
import glob
import json
import statistics

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("groups", nargs="+", help="mu_parts=log-glob, baseline first (quote glob)")
parser.add_argument("--single-gpu-seconds", type=float, required=True,
                    help="Measured same-code 1-GPU median; required for end-to-end efficiency")
args = parser.parse_args()
if args.single_gpu_seconds <= 0:
    parser.error("single-GPU reference time must be positive")
baseline = None
for group in args.groups:
    mu, pattern = group.split("=", 1)
    mu = int(mu)
    ranks = []
    for path in sorted(glob.glob(pattern)):
        rows = []
        with open(path) as stream:
            for line in stream:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        ranks.append(rows)
    starts = [next((r for r in rows if r.get("phase") == "start"), None) for rows in ranks]
    ends = [next((r for r in rows if r.get("phase") == "complete"), None) for rows in ranks]
    if (not ranks or not all(starts) or not all(ends)
            or len(ranks) != starts[0]["process_count"]):
        print(json.dumps({"mu_parts": mu, "status": "incomplete", "pattern": pattern}))
        continue
    assert {r["process_index"] for r in starts} == set(range(len(ranks)))
    assert all(r["layout"] == [16, 1, mu, 2] for r in starts)
    samples = [{r["step"]: r for r in rows if r.get("timed")} for rows in ranks]
    steps = range(starts[0]["warmup"] + 1, starts[0]["warmup"] + starts[0]["timed_steps"] + 1)
    times = [max(rank[i]["seconds"] for rank in samples) for i in steps]
    median = statistics.median(times)
    if mu == 1:
        baseline = median
    print(json.dumps({"mu_parts": mu, "gpus": starts[0]["device_count"],
        "all_finite": all(r["all_finite"] for r in ends), "median_seconds": median,
        "min_seconds": min(times), "max_seconds": max(times),
        "speedup_vs_32gpu": None if baseline is None else baseline / median,
        "incremental_efficiency": None if baseline is None else baseline / (mu * median),
        "speedup_vs_1gpu": args.single_gpu_seconds / median,
        "strong_scaling_efficiency": args.single_gpu_seconds / (starts[0]["device_count"] * median),
        "meets_50pct": args.single_gpu_seconds / (starts[0]["device_count"] * median) > 0.5,
        "peak_GB": max(m["peak_bytes_in_use"] for r in ends for m in r["memory"]) / 1.e9,
        "rank0_mean_components": {key: statistics.mean(r["timing"][key] for r in samples[0].values())
            for key in ("kinetic_fused", "maxwell", "ohm", "other")}}))
