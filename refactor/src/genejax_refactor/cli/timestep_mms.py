"""Run the GeneJAX timestep manufactured-solution sanity check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genejax_refactor.validation.timestep_mms import TimestepMMSConfig, run_timestep_mms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-time", type=float, default=0.75)
    parser.add_argument("--steps", type=int, nargs="+", default=[4, 8, 16, 32])
    parser.add_argument(
        "--schemes",
        nargs="+",
        choices=("rk4", "rk4-3/8"),
        default=["rk4", "rk4-3/8"],
    )
    parser.add_argument("--min-observed-order", type=float, default=3.75)
    parser.add_argument("--final-error-tol", type=float, default=1.0e-7)
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = run_timestep_mms(
        TimestepMMSConfig(
            final_time=args.final_time,
            step_counts=tuple(args.steps),
            schemes=tuple(args.schemes),
            min_observed_order=args.min_observed_order,
            final_error_tol=args.final_error_tol,
        )
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    return 0 if bool(report["ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
