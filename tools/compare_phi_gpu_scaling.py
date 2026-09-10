"""Compare saved phi-scaling benchmark arrays without gathering them on a GPU."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--tolerance", type=float, default=1.e-8)
    parser.add_argument("--parts", type=int, choices=(2, 4), default=4)
    args = parser.parse_args()
    sharded_name = {2: "two_gpu", 4: "four_gpu"}[args.parts]
    one_dir = args.root / "one_gpu" / "rank_00000"
    one = json.loads((one_dir / "timing.json").read_text())
    ranks = sorted((args.root / sharded_name).glob("rank_*/timing.json"))
    reports = [json.loads(path.read_text()) for path in ranks]
    assert len(reports) == args.parts
    assert [r["rank"] for r in reports] == list(range(args.parts))
    assert reports[0]["phi_slice"][0] == 0
    assert reports[-1]["phi_slice"][1] == one["shape"][0]
    for previous, current in zip(reports, reports[1:], strict=False):
        assert previous["phi_slice"][1] == current["phi_slice"][0]
    for report in reports:
        for key in ("step", "time", "dt", "solver", "tol", "atol", "maxiter", "preconditioner_precision"):
            assert report[key] == one[key], key
        assert report["all_finite"]

    samples_one = np.asarray(one["step_seconds"])
    samples_four = np.max([r["step_seconds"] for r in reports], axis=0)
    speedup = float(samples_one.mean() / samples_four.mean())
    result = {
        "case": one["params"], "global_shape": one["shape"],
        "device": one["device"], "hostname": one["hostname"],
        "solver": one["solver"], "solver_tolerance": one["tol"],
        "final_step": one["step"], "final_time": one["time"],
        "warmup_steps": len(one["warmup_seconds"]), "measured_steps": len(samples_one),
        "timing_scope": "Synchronized prepared RK4 timestep; setup, compilation warmup, I/O and inter-step barriers excluded. Distributed samples use the slowest rank for each step.",
        "one_gpu": {
            "samples_seconds": samples_one.tolist(),
            "mean_seconds": float(samples_one.mean()), "median_seconds": float(np.median(samples_one)),
            "peak_bytes": one["device_memory"].get("peak_bytes_in_use"),
        },
        sharded_name: {
            "samples_seconds": samples_four.tolist(),
            "mean_seconds": float(samples_four.mean()), "median_seconds": float(np.median(samples_four)),
            "peak_bytes_per_rank": [r["device_memory"].get("peak_bytes_in_use") for r in reports],
        },
        "speedup": speedup, "parallel_efficiency": speedup / args.parts,
        "consistency_tolerance": args.tolerance, "comparison": {},
    }
    for stage in ("initial", "final"):
        result["comparison"][stage] = {}
        for component in ("distribution", "phi", "apar", "bpar", "epar"):
            reference = np.load(one_dir / f"{stage}_{component}.npy", mmap_mode="r")
            error2 = norm2 = max_error = max_reference = 0.
            finite = True
            for path, report in zip(ranks, reports, strict=True):
                actual = np.load(path.parent / f"{stage}_{component}.npy", mmap_mode="r")
                start, end = report["phi_slice"]
                assert actual.shape == reference[start:end].shape
                for local, global_index in enumerate(range(start, end)):
                    a, b = np.asarray(actual[local]), np.asarray(reference[global_index])
                    finite = finite and bool(np.isfinite(a).all() and np.isfinite(b).all())
                    difference = a - b
                    error2 += float(np.sum(difference * difference))
                    norm2 += float(np.sum(b * b))
                    max_error = max(max_error, float(np.max(np.abs(difference))))
                    max_reference = max(max_reference, float(np.max(np.abs(b))))
            relative_l2 = float(np.sqrt(error2 / max(norm2, 1.e-300)))
            relative_linf = max_error / max(max_reference, 1.e-300)
            result["comparison"][stage][component] = {
                "relative_l2": relative_l2, "normalized_max_error": relative_linf,
                "max_absolute_error": max_error, "finite": finite,
                "passed": finite and relative_l2 <= args.tolerance and relative_linf <= args.tolerance,
            }
    result["initial_consistent"] = all(value["passed"] for value in result["comparison"]["initial"].values())
    result["final_consistent"] = all(value["passed"] for value in result["comparison"]["final"].values())
    result["consistent"] = result["initial_consistent"] and result["final_consistent"]
    (args.root / ("comparison_2gpu.json" if args.parts == 2 else "comparison.json")).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["consistent"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
