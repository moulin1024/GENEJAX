"""Compare warmed timings and saved states for phi × species GPU layouts."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare_arrays(reference_path, actual_path, tolerance):
    reference = np.load(reference_path, mmap_mode="r")
    actual = np.load(actual_path, mmap_mode="r")
    if actual.shape != reference.shape:
        raise ValueError(f"shape mismatch: {actual_path}")
    error2 = norm2 = max_error = max_reference = 0.
    finite = True
    for index in range(reference.shape[0]):
        a, b = np.asarray(actual[index]), np.asarray(reference[index])
        finite &= bool(np.isfinite(a).all() and np.isfinite(b).all())
        difference = a - b
        error2 += float(np.sum(difference * difference))
        norm2 += float(np.sum(b * b))
        max_error = max(max_error, float(np.max(np.abs(difference))))
        max_reference = max(max_reference, float(np.max(np.abs(b))))
    relative_l2 = float(np.sqrt(error2 / max(norm2, 1.e-300)))
    relative_linf = max_error / max(max_reference, 1.e-300)
    return dict(relative_l2=relative_l2, normalized_max_error=relative_linf,
                max_absolute_error=max_error, finite=finite,
                passed=finite and relative_l2 <= tolerance and relative_linf <= tolerance)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--baseline", type=Path, required=True, help="Previous run's 1x1 directory")
    p.add_argument("--tolerance", type=float, default=1.e-8)
    args = p.parse_args()
    if args.tolerance <= 0:
        p.error("tolerance must be positive")
    baseline = json.loads((args.baseline / "timing.json").read_text())
    reports = {layout: json.loads((args.root / layout / "timing.json").read_text())
               for layout in ("1x1", "1x2", "2x2")}
    reference_time = float(np.mean(reports["1x1"]["step_seconds"]))
    result = {"tolerance": args.tolerance, "baseline": str(args.baseline), "layouts": {}}
    for layout, report in reports.items():
        for key in ("shape", "step", "time", "dt"):
            if report[key] != baseline[key]:
                raise ValueError(f"inconsistent {key} in {layout}")
        seconds = float(np.mean(report["step_seconds"]))
        entry = {"mean_seconds": seconds, "speedup_vs_fixed_1x1": reference_time / seconds,
                 "speedup_vs_previous_1x1": baseline["mean_seconds"] / seconds,
                 "comparisons": {}}
        # Every layout is checked against both the pre-fix result and fixed 1x1.
        references = {"previous_1x1": args.baseline}
        if layout != "1x1":
            references["fixed_1x1"] = args.root / "1x1"
        for label, reference in references.items():
            comparison = {}
            for stage in ("initial", "final"):
                for name in ("distribution", "phi", "apar", "bpar", "epar"):
                    filename = f"{stage}_{name}.npy"
                    comparison[f"{stage}_{name}"] = compare_arrays(reference / filename, args.root / layout / filename, args.tolerance)
            entry["comparisons"][label] = comparison
        result["layouts"][layout] = entry
        print(layout, seconds, "compared", flush=True)
    result["passed"] = all(item["passed"] for entry in result["layouts"].values()
                           for comparison in entry["comparisons"].values() for item in comparison.values())
    (args.root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
