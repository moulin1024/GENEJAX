"""Run refactor time stepping from a case namelist."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genejax_refactor.io import serialize_runtime_report
from genejax_refactor.workflows import RunRequest, run_case


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("namelist", type=Path)
    parser.add_argument("--mesh", type=Path, default=None)
    parser.add_argument("--equilibrium", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--field-solver", choices=("direct", "gmg", "multigrid"), default="gmg")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    request = RunRequest.from_paths(
        args.namelist,
        mesh=args.mesh,
        equilibrium=args.equilibrium,
        output_dir=args.output_dir,
        field_solver=args.field_solver,
    )
    artifacts = run_case(request)
    print(json.dumps(serialize_runtime_report(artifacts.report), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
