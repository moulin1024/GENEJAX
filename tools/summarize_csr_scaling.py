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
    peak = None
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
        for row in rows:
            for memory in row.get("memory", []):
                if memory is not None and memory.get("peak_bytes_in_use") is not None:
                    peak = max(peak or 0, memory["peak_bytes_in_use"])
    first = starts[0]
    if set(ranks) != set(range(first["process_count"])):
        raise ValueError("missing ranks")
    for start in starts:
        if any(start[key] != first[key] for key in ("layout", "device_count", "params", "environment", "warmup", "timed_steps")):
            raise ValueError("rank configuration mismatch")
        if start.get("rz_parts", 1) != first.get("rz_parts", 1):
            raise ValueError("rank RZ configuration mismatch")
        if start.get("memory_mode", "bounded") != first.get("memory_mode", "bounded"):
            raise ValueError("rank memory policy mismatch")
        if start.get("scheme", "ferk4") != first.get("scheme", "ferk4"):
            raise ValueError("rank integrator mismatch")
    step_ids = sorted(ranks[0])
    seconds = statistics.median(max(samples[i]["seconds"] for samples in ranks.values()) for i in step_ids)
    critical = [max((samples[i] for samples in ranks.values()), key=lambda row: row["seconds"]) for i in step_ids]
    return {"job": job, "layout": first["layout"], "rz_parts": first.get("rz_parts", 1), "gpus": first["device_count"],
            "memory_mode": first.get("memory_mode", "bounded"),
            "scheme": first.get("scheme", "ferk4"),
            "critical_rank_mean_components": {key: statistics.mean(row["timing"][key] for row in critical)
                for key in critical[0].get("timing", {})},
            "seconds": seconds, "speedup_vs_reference": reference / seconds,
            "reference_gpus": reference_gpus, "reference_seconds": reference,
            "efficiency_percent": 100 * reference * reference_gpus / (first["device_count"] * seconds),
            "peak_GB": None if peak is None else peak / 1e9,
            "memory_peak_kind": ("managed_allocator_live" if
                str(first["environment"].get("TF_FORCE_UNIFIED_MEMORY", "")).lower() in {"true", "1"}
                else "allocator_live"),
            "environment": first["environment"], "params": first["params"]}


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
