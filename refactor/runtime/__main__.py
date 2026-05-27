"""Run the functional runtime skeleton audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .audit import audit_static_context_against_ref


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
    parser.add_argument("--params", type=Path, default=Path("refactor/audit_ref/default/params_in.txt"))
    parser.add_argument("--mesh", type=Path, default=Path("refactor/audit_ref/default/mesh.nc"))
    parser.add_argument("--equilibrium", type=Path, default=Path("refactor/audit_ref/default/TCV-X21.nc"))
    parser.add_argument("--checkpoint", type=Path, default=Path("refactor/audit_ref/default/checkpoints/part_1/checkpoint_1.nc"))
    parser.add_argument("--next-checkpoint", type=Path, default=Path("refactor/audit_ref/default/checkpoints/part_2/checkpoint_1.nc"))
    parser.add_argument("--mom-2d", type=Path, default=Path("refactor/audit_ref/diagnostic/part_1/mom_2d.nc"))
    parser.add_argument("--em-fields", type=Path, default=Path("refactor/audit_ref/diagnostic/part_1/em_fields.nc"))
    parser.add_argument("--output", type=Path, default=Path("refactor/audit_ref/reports/runtime_static_context_audit.json"))
    parser.add_argument("--phi-index", type=int, default=0)
    parser.add_argument("--spline-backend", choices=("scipy", "parallax-numpy"), default="parallax-numpy")
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument("--diagnostic", action="store_true", help="also compare GENEX em_fields and mom_2d diagnostics")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = audit_static_context_against_ref(
        params_path=args.params,
        mesh_path=args.mesh,
        equilibrium_path=args.equilibrium,
        checkpoint_path=args.checkpoint,
        next_checkpoint_path=args.next_checkpoint,
        mom_2d_path=args.mom_2d,
        em_fields_path=args.em_fields,
        phi_index=args.phi_index,
        spline_backend=args.spline_backend,
        rk4_substeps=args.rk4_substeps,
        include_diagnostics=args.diagnostic,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_value(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    print(f"passed={report['passed']}")
    print(
        "context: "
        f"n_mesh={report['context']['n_mesh']} "
        f"n_species={report['context']['n_species']} "
        f"dt={report['context']['dt']}"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
