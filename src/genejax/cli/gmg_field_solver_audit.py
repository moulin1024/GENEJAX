"""Run the standalone GMG field-solver MMS audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from genejax.field_solver.validation.annulus_mms import AnnulusMMSConfig, run_annulus_mms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--levels", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--inner-radius", type=float, default=0.22)
    parser.add_argument("--outer-radius", type=float, default=0.45)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--weight-amplitude", type=float, default=0.5)
    parser.add_argument("--rtol", type=float, default=1.0e-8)
    parser.add_argument("--atol", type=float, default=1.0e-12)
    parser.add_argument("--maxiter", type=int, default=80)
    parser.add_argument("--presweeps", type=int, default=4)
    parser.add_argument("--postsweeps", type=int, default=4)
    parser.add_argument("--coarse-sweeps", type=int, default=20)
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = AnnulusMMSConfig(
        n=args.n,
        levels=args.levels,
        batch_size=args.batch_size,
        inner_radius=args.inner_radius,
        outer_radius=args.outer_radius,
        alpha=args.alpha,
        weight_amplitude=args.weight_amplitude,
        rtol=args.rtol,
        atol=args.atol,
        maxiter=args.maxiter,
        presweeps=args.presweeps,
        postsweeps=args.postsweeps,
        coarse_sweeps=args.coarse_sweeps,
    )
    solver = run_annulus_mms(config)
    report: dict[str, Any] = {
        "schema": "genejax.field_solver.gmg_audit.v1",
        "ok": bool(solver["ok"]),
        "solver": solver,
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
