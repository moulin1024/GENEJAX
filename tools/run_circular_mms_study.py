#!/usr/bin/env python3
"""Optional GPU convergence study; the regular MMS test uses one small case."""

import argparse
import gc
import json
import sys
from pathlib import Path

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from circular_mms import write_case  # noqa: E402
from test_circular_mms_gpu import _errors, _run, _snapshot  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".validation" / "circular-mms-study")
    args = parser.parse_args()
    if not any(device.platform == "gpu" for device in jax.devices()):
        parser.error("the convergence study requires a JAX GPU device")
    args.output.mkdir(parents=True, exist_ok=True)
    reports = []
    temporal = {}
    for spacing, nvp in ((0.08, 32), (0.04, 64), (0.02, 128)):
        root = args.output / f"h-{spacing}"
        params = write_case(root, spacing=spacing, nphi=16, nvp=nvp, nmu=12)
        artifacts, case = _run(params, root / "reference", dt=0.01, steps=10)
        errors, maximum = _errors(case, artifacts.run_result.state)
        reports.append({"spacing": spacing, "errors": errors, "max_errors": maximum})
        if spacing == 0.04:
            reference = _snapshot(artifacts.run_result.state)
            snapshots = []
            for dt in (0.02, 0.005):
                other, _ = _run(params, root / f"dt-{dt}", dt=dt, steps=round(0.1 / dt))
                snapshots.append(_snapshot(other.run_result.state))
                del other
            coarse, fine = snapshots
            for key in reference:
                temporal[key] = float(
                    np.linalg.norm(coarse[key] - reference[key])
                    / np.linalg.norm(reference[key] - fine[key])
                )
            del reference, snapshots, coarse, fine
        del artifacts, case
        jax.clear_caches()
        gc.collect()
        result = {"spatial": reports, "temporal_difference_ratios": temporal}
        (args.output / "convergence.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
