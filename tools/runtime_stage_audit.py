#!/usr/bin/env python
"""Compare JAX runtime RK4 stage artifacts against GENEX stage dumps."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from refactor.runtime.audit.stage import audit_genex_stage_dumps


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if hasattr(value, "shape"):
        arr = np.asarray(value)
        if arr.shape == ():
            return arr.item()
        return arr.tolist()
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump-dir", type=Path, default=Path("refactor/audit_ref/perturbation_direct/stage"))
    parser.add_argument("--params", type=Path, default=Path("refactor/audit_ref/perturbation_direct/params_in.txt"))
    parser.add_argument("--mesh", type=Path, default=Path("refactor/audit_ref/perturbation_direct/mesh.nc"))
    parser.add_argument("--equilibrium", type=Path, default=Path("refactor/audit_ref/perturbation_direct/TCV-X21.nc"))
    parser.add_argument(
        "--restart",
        type=Path,
        required=True,
        help="Initial full restart file. Stage audit never constructs an implicit initial state.",
    )
    parser.add_argument("--output", type=Path, default=Path("refactor/audit_ref/perturbation_direct/reports/runtime_stage_audit.json"))
    parser.add_argument("--spline-backend", choices=("scipy", "parallax-numpy"), default="parallax-numpy")
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument(
        "--initial-perturbation",
        choices=("frozen", "params", "none", "deterministic_noise"),
        default="params",
        help=(
            "Initial perturbation semantics for the replay. "
            "'frozen' is retained for old unperturbed dumps and maps to 'none'; "
            "'params' uses the params file as-is."
        ),
    )
    parser.add_argument("--atol", type=float, default=1.0e-9)
    parser.add_argument("--rtol", type=float, default=0.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.initial_perturbation == "params":
        initial_perturbation_override = None
    elif args.initial_perturbation == "frozen":
        initial_perturbation_override = "none"
    else:
        initial_perturbation_override = args.initial_perturbation
    report = audit_genex_stage_dumps(
        dump_dir=args.dump_dir,
        params_path=args.params,
        mesh_path=args.mesh,
        equilibrium_path=args.equilibrium,
        restart_path=args.restart,
        spline_backend=args.spline_backend,
        rk4_substeps=args.rk4_substeps,
        initial_perturbation_override=initial_perturbation_override,
        atol=args.atol,
        rtol=args.rtol,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(_json_value(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {args.output}")
    print(f"passed={report['passed']}")
    for stage, labels in report["stages"].items():
        failed = [label for label, item in labels.items() if not item["passed"]]
        print(f"stage {stage}: failed={failed or 'none'}")
    print(f"final_state_s4: passed={report['final_state_s4']['passed']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
