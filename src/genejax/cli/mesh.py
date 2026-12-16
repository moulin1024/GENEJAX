"""Generate a GENEX/PARALLAX-compatible mesh artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from genejax.io.params import read_run_config
from genejax.mesh.pipeline import generate_mesh_nc


def parse_args() -> argparse.Namespace:
    """Parse ``genejax mesh`` CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("namelist", nargs="?", type=Path)
    parser.add_argument("--params", type=Path, default=None, help="Alias for the positional namelist.")
    parser.add_argument("--equilibrium", type=Path, default=None)
    parser.add_argument("--output-mesh", type=Path, default=None)
    parser.add_argument("--phi-index", type=int, action="append", default=None)
    parser.add_argument("--flip-z", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--poloidal-field-factor", type=float, default=1.0)
    parser.add_argument("--l-ref", type=float, default=None)
    parser.add_argument("--b-ref", type=float, default=None)
    parser.add_argument("--equilibrium-l-ref-fallback", type=float, default=1.0)
    parser.add_argument("--equilibrium-b-ref-fallback", type=float, default=1.0)
    parser.add_argument("--spline-degree", type=int, default=3)
    parser.add_argument(
        "--spline-backend",
        choices=("auto", "scipy", "parallax-numpy", "parallax-cupy"),
        default="auto",
    )
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--audit-maps", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--zero-unmapped-fll", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--report", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    """Generate a single-layer ``mesh.nc`` artifact and print its JSON report."""
    args = parse_args()
    params_path = resolve_params_path(args)
    output_mesh = resolve_output_mesh(args, params_path)
    equilibrium = resolve_equilibrium_path(args, params_path)
    spline_backend = None if args.spline_backend == "auto" else str(args.spline_backend)
    report = generate_mesh_nc(
        output_mesh_path=output_mesh,
        equilibrium_path=equilibrium,
        params_path=params_path,
        phi_indices=args.phi_index,
        flip_z=bool(args.flip_z),
        poloidal_field_factor=float(args.poloidal_field_factor),
        l_ref=args.l_ref,
        b_ref=args.b_ref,
        equilibrium_l_ref_fallback=float(args.equilibrium_l_ref_fallback),
        equilibrium_b_ref_fallback=float(args.equilibrium_b_ref_fallback),
        spline_degree=int(args.spline_degree),
        rk4_substeps=int(args.rk4_substeps),
        audit_maps=bool(args.audit_maps),
        zero_unmapped_fll=bool(args.zero_unmapped_fll),
        geometry_backend=str(args.backend),
        spline_backend_override=spline_backend,
        progress=lambda message: print(f"[mesh] {message}", flush=True),
    )
    print(json.dumps(_json_value(report), indent=2, sort_keys=True), flush=True)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(_json_value(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def resolve_params_path(args: argparse.Namespace) -> Path:
    """Resolve and validate the namelist path from positional or ``--params`` CLI args."""
    if args.params is not None and args.namelist is not None:
        raise SystemExit("pass either positional namelist or --params, not both")
    path = args.params if args.params is not None else args.namelist
    if path is None:
        path = Path("params_in.txt")
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"namelist not found: {path}")
    return path


def resolve_output_mesh(args: argparse.Namespace, params_path: Path) -> Path:
    """Resolve the destination mesh NetCDF path (defaults to ``mesh.nc`` beside ``params_path``)."""
    if args.output_mesh is not None:
        return Path(args.output_mesh)
    return params_path.parent / "mesh.nc"


def resolve_equilibrium_path(args: argparse.Namespace, params_path: Path) -> Path:
    """Resolve the equilibrium NetCDF path from CLI override or ``&equi_numerical_params``."""
    if args.equilibrium is not None:
        path = Path(args.equilibrium)
        if not path.is_absolute():
            path = params_path.parent / path
    else:
        run = read_run_config(params_path)
        path = Path(run.numerical_equilibrium.path_to_netcdf)
        if not path.is_absolute():
            path = params_path.parent / path
        if path.is_dir() and run.numerical_equilibrium.equilibrium_case:
            path = path / f"{run.numerical_equilibrium.equilibrium_case}.nc"
        if path.suffix == "" and run.numerical_equilibrium.equilibrium_case and not path.exists():
            path = path.with_suffix(".nc")
    if not path.exists():
        raise SystemExit(f"equilibrium file not found: {path}")
    return path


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
