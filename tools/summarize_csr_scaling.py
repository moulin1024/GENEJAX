"""Summarize complete CSR benchmarks using the slowest rank at each step."""
import argparse
import json
from pathlib import Path
import statistics


def summarize(directory, job, reference, reference_gpus=1):
    files = sorted(directory.glob(f"csr-scaling.{job}.rank*.out"))
    if not files:
        raise ValueError("no rank logs yet")
    ranks = {}
    starts = []
    peak = 0
    for path in files:
        rows = []
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # module/profiler messages are not benchmark records
        start = next((r for r in rows if r.get("phase") == "start"), None)
        end = next((r for r in rows if r.get("phase") == "complete"), None)
        if start is None or end is None:
            raise ValueError(f"{path.name}: incomplete")
        if not end["all_finite"]:
            raise ValueError(f"{path.name}: nonfinite state")
        rank = start["process_index"]
        if rank in ranks:
            raise ValueError("duplicate rank")
        samples = {r["step"]: r for r in rows if r.get("timed")}
        expected = set(range(start["warmup"] + 1, start["warmup"] + start["timed_steps"] + 1))
        if set(samples) != expected:
            raise ValueError(f"{path.name}: missing measured steps")
        ranks[rank] = samples
        starts.append(start)
        peak = max(peak, *(m["peak_bytes_in_use"] for r in rows for m in r.get("memory", [])))
    first = starts[0]
    if set(ranks) != set(range(first["process_count"])):
        raise ValueError("missing ranks")
    for start in starts:
        if any(start[key] != first[key] for key in ("layout", "device_count", "params", "environment", "warmup", "timed_steps")):
            raise ValueError("rank configuration mismatch")
    step_ids = sorted(ranks[0])
    seconds = statistics.median(max(samples[i]["seconds"] for samples in ranks.values()) for i in step_ids)
    return {"job": job, "layout": first["layout"], "gpus": first["device_count"],
            "seconds": seconds, "speedup_vs_reference": reference / seconds,
            "reference_gpus": reference_gpus, "reference_seconds": reference,
            "efficiency_percent": 100 * reference * reference_gpus / (first["device_count"] * seconds),
            "peak_GB": peak / 1e9, "environment": first["environment"], "params": first["params"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+", type=int)
    parser.add_argument("--directory", type=Path, default=Path.cwd())
    references = parser.add_mutually_exclusive_group(required=True)
    references.add_argument("--single-gpu-seconds", type=float,
                        help="matching CSR one-GPU reference (same case and numerics)")
    references.add_argument("--reference-seconds", type=float,
                            help="matching reference runtime for --reference-gpus")
    parser.add_argument("--reference-gpus", type=int, default=1,
                        help="GPU count of the reference; use 4 for a GH200 node")
    args = parser.parse_args()
    reference = args.single_gpu_seconds if args.single_gpu_seconds is not None else args.reference_seconds
    if reference <= 0 or args.reference_gpus <= 0:
        parser.error("reference time and GPU count must be positive")
    if args.single_gpu_seconds is not None and args.reference_gpus != 1:
        parser.error("use --reference-seconds for a multi-GPU reference")
    for job in args.jobs:
        try:
            print(json.dumps(summarize(args.directory, job, reference, args.reference_gpus)))
        except ValueError as error:
            print(json.dumps({"job": job, "status": str(error)}))


if __name__ == "__main__":
    main()
