"""Generate a mesh and compare it with an explicit GENEX reference artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from genejax.cli.mesh import resolve_equilibrium_path, resolve_params_path
from genejax.mesh.pipeline import generate_mesh_nc
from genejax.mesh.validation.compare import compare_mesh_files


def parse_args() -> argparse.Namespace:
    """Parse ``genejax-mesh-audit`` CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("namelist", nargs="?", type=Path)
    parser.add_argument("--params", type=Path, default=None)
    parser.add_argument("--equilibrium", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=Path("solver_mesh_audit"))
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--phi-index", type=int, action="append", default=None)
    parser.add_argument("--atol", type=float, default=1.0e-9)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--reference-mesh", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    """Generate a mesh, compare it against ``--reference-mesh``, and write the JSON audit."""
    args = parse_args()
    params_path = resolve_params_path(args).resolve()
    equilibrium_path = resolve_equilibrium_path(args, params_path).resolve()
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    actual_mesh = work_dir / "solver_mesh.nc"
    expected_mesh = args.reference_mesh.resolve()
    if not expected_mesh.is_file():
        raise SystemExit(f"reference mesh not found: {expected_mesh}")
    if expected_mesh == actual_mesh.resolve():
        raise SystemExit("reference mesh and generated mesh must be different files")

    solver_report = generate_mesh_nc(
        output_mesh_path=actual_mesh,
        equilibrium_path=equilibrium_path,
        params_path=params_path,
        phi_indices=args.phi_index,
        geometry_backend="numpy",
        progress=lambda message: print(f"[solver-mesh] {message}", flush=True),
    )

    comparison = compare_mesh_files(actual_mesh, expected_mesh, atol=float(args.atol), rtol=float(args.rtol))
    report = {
        "schema": "genejax.mesh.oracle_audit.v1",
        "ok": bool(comparison.ok),
        "params": str(params_path),
        "equilibrium": str(equilibrium_path),
        "actual_mesh": str(actual_mesh),
        "expected_mesh": str(expected_mesh),
        "solver_generation": solver_report,
        "comparison": comparison.report(),
    }
    report_path = args.report if args.report is not None else work_dir / "mesh_oracle_audit.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(_json_value(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(_json_value(report["comparison"]), indent=2, sort_keys=True), flush=True)
    print(f"[mesh-audit] wrote {report_path}", flush=True)
    return 0 if comparison.ok else 1


def _json_value(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return value


if __name__ == "__main__":
    raise SystemExit(main())
