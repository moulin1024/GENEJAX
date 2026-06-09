"""Generate a refactor mesh and compare it with the legacy GeneJAX oracle."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from genejax_refactor.cli.mesh import resolve_equilibrium_path, resolve_params_path
from genejax_refactor.mesh.pipeline import generate_mesh_nc
from genejax_refactor.mesh.validation.compare import compare_mesh_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("namelist", nargs="?", type=Path)
    parser.add_argument("--params", type=Path, default=None)
    parser.add_argument("--equilibrium", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=Path("refactor_mesh_audit"))
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--phi-index", type=int, action="append", default=None)
    parser.add_argument("--atol", type=float, default=1.0e-9)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--keep-work-dir", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    params_path = resolve_params_path(args).resolve()
    equilibrium_path = resolve_equilibrium_path(args, params_path).resolve()
    work_dir = Path(args.work_dir)
    if work_dir.exists() and not args.keep_work_dir:
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    actual_mesh = work_dir / "refactor_mesh.nc"
    expected_mesh = work_dir / "legacy_mesh.nc"

    refactor_report = generate_mesh_nc(
        output_mesh_path=actual_mesh,
        equilibrium_path=equilibrium_path,
        params_path=params_path,
        phi_indices=args.phi_index,
        geometry_backend="numpy",
        progress=lambda message: print(f"[refactor-mesh] {message}", flush=True),
    )

    legacy_command = [
        sys.executable,
        "-m",
        "genejax.mesh",
        str(params_path),
        "--equilibrium",
        str(equilibrium_path),
        "--output-mesh",
        str(expected_mesh),
        "--no-audit",
    ]
    if args.phi_index is not None:
        for phi_index in args.phi_index:
            legacy_command.extend(["--phi-index", str(phi_index)])
    env = os.environ.copy()
    legacy_src = str(Path(__file__).resolve().parents[4] / "src")
    env["PYTHONPATH"] = legacy_src + os.pathsep + env.get("PYTHONPATH", "")
    print(f"[legacy-mesh] {' '.join(legacy_command)}", flush=True)
    legacy = subprocess.run(legacy_command, cwd=Path(__file__).resolve().parents[4], env=env, text=True)
    if legacy.returncode != 0:
        raise SystemExit(int(legacy.returncode))

    comparison = compare_mesh_files(actual_mesh, expected_mesh, atol=float(args.atol), rtol=float(args.rtol))
    report = {
        "schema": "genejax_refactor.mesh.oracle_audit.v1",
        "ok": bool(comparison.ok),
        "params": str(params_path),
        "equilibrium": str(equilibrium_path),
        "actual_mesh": str(actual_mesh),
        "expected_mesh": str(expected_mesh),
        "refactor_generation": refactor_report,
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
