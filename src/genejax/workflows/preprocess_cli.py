"""Generate a GENEX/PARALLAX-compatible ``mesh.nc`` for one case."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from genejax.io.params import read_namelist_subset, read_run_config
from genejax.jax.phi_sharding import PHI_STATIC_RHS_HALO_WIDTH
from genejax.workflows.build_mesh import generate_mesh_nc


PHI_SHARDING_RECOMMENDED_LOCAL_PHI = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "namelist",
        nargs="?",
        type=Path,
        help="GENEX-style namelist, usually params_in.txt in the case directory.",
    )
    parser.add_argument("--template-mesh", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--output-mesh", type=Path, default=None, help="Defaults to mesh.nc next to the namelist.")
    parser.add_argument(
        "--equilibrium",
        type=Path,
        default=None,
        help="Defaults to equi_numerical_params.path_to_netcdf from the namelist.",
    )
    parser.add_argument("--params", type=Path, default=None, help="Legacy alias for the positional namelist.")
    parser.add_argument("--report", type=Path, default=None, help="Defaults to mesh_audit.json next to the output mesh.")
    parser.add_argument("--phi-index", type=int, action="append", default=None)
    parser.add_argument("--flip-z", action="store_true", default=True)
    parser.add_argument("--no-flip-z", dest="flip_z", action="store_false")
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
        help="Spline evaluator for mesh generation. auto uses PARALLAX semantics: parallax-numpy for NumPy and parallax-cupy for CuPy.",
    )
    parser.add_argument(
        "--audit-spline-backend",
        choices=("auto", "scipy", "parallax-numpy"),
        default="auto",
        help="Reference spline evaluator for --audit. auto uses the generation backend, except CuPy generation is checked against parallax-numpy.",
    )
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument("--backend", choices=("numpy", "cupy"), default="numpy")
    parser.add_argument("--mesh-layout", choices=("legacy", "compressed"), default="legacy")
    parser.add_argument("--audit-maps", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--zero-unmapped-fll", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--audit", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--atol", type=float, default=1.0e-9)
    parser.add_argument("--trace-atol", type=float, default=1.0e-9)
    parser.add_argument("--derived-atol", type=float, default=1.0e-9)
    parser.add_argument("--map-atol", type=float, default=1.0e-9)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    params_path = _resolve_params_path(args)
    output_mesh = _resolve_output_mesh(args, params_path)
    equilibrium = _resolve_equilibrium_path(args, params_path)
    report_path = args.report if args.report is not None else output_mesh.with_name("mesh_audit.json")
    t0 = time.perf_counter()
    audit = None
    audit_output = None
    audit_elapsed = None
    print("[preprocess] starting host preprocessing", flush=True)
    print(f"[preprocess] params: {params_path}", flush=True)
    if args.template_mesh is not None:
        print(f"[preprocess] ignoring legacy template mesh: {args.template_mesh}", flush=True)
    print("[preprocess] mesh schema/topology: generated", flush=True)
    print(f"[preprocess] equilibrium: {equilibrium}", flush=True)
    print(f"[preprocess] output mesh: {output_mesh}", flush=True)
    print(f"[preprocess] backend: {args.backend}", flush=True)
    print(f"[preprocess] mesh layout: {args.mesh_layout}", flush=True)
    if args.phi_index is not None:
        print(f"[preprocess] phi indices: {args.phi_index}", flush=True)
    else:
        print("[preprocess] phi indices: all", flush=True)
    print(f"[preprocess] spline backend: {args.spline_backend}", flush=True)
    _preflight_phi_sharding(params_path)

    mesh_t0 = time.perf_counter()
    spline_backend = None if args.spline_backend == "auto" else args.spline_backend
    mesh_report = generate_mesh_nc(
        template_mesh_path=args.template_mesh,
        output_mesh_path=output_mesh,
        equilibrium_path=equilibrium,
        params_path=params_path,
        phi_indices=args.phi_index,
        flip_z=args.flip_z,
        poloidal_field_factor=args.poloidal_field_factor,
        l_ref=args.l_ref,
        b_ref=args.b_ref,
        equilibrium_l_ref_fallback=args.equilibrium_l_ref_fallback,
        equilibrium_b_ref_fallback=args.equilibrium_b_ref_fallback,
        spline_degree=args.spline_degree,
        rk4_substeps=args.rk4_substeps,
        audit_maps=args.audit_maps,
        zero_unmapped_fll=args.zero_unmapped_fll,
        geometry_backend=args.backend,
        mesh_layout=args.mesh_layout,
        spline_backend_override=spline_backend,
        progress=lambda message: print(f"[preprocess] {message}", flush=True),
    )
    mesh_elapsed = time.perf_counter() - mesh_t0
    print(f"[preprocess] mesh generation done in {mesh_elapsed:.3f}s", flush=True)

    if args.audit:
        from genejax.mesh.audit import parallax_mesh_audit, write_parallax_mesh_audit

        audit_t0 = time.perf_counter()
        print("[preprocess] running GENEX/PARALLAX mesh audit", flush=True)
        generated_spline_backend = str(mesh_report.get("spline_backend", "parallax-numpy"))
        if args.audit_spline_backend == "auto":
            audit_spline_backend = (
                "parallax-numpy" if generated_spline_backend == "parallax-cupy" else generated_spline_backend
            )
        else:
            audit_spline_backend = args.audit_spline_backend
        audit = parallax_mesh_audit(
            mesh_path=output_mesh,
            equilibrium_path=equilibrium,
            params_path=params_path,
            flip_z=args.flip_z,
            poloidal_field_factor=args.poloidal_field_factor,
            l_ref=args.l_ref,
            b_ref=args.b_ref,
            equilibrium_l_ref_fallback=args.equilibrium_l_ref_fallback,
            equilibrium_b_ref_fallback=args.equilibrium_b_ref_fallback,
            spline_degree=args.spline_degree,
            spline_backend=audit_spline_backend,
            phi_index=args.phi_index[0] if args.phi_index else 0,
            audit_maps=args.audit_maps,
            trace_atol=args.trace_atol,
            trace_rtol=args.atol,
            derived_atol=args.derived_atol,
            derived_rtol=args.atol,
            map_atol=args.map_atol,
            map_rtol=args.atol,
        )
        audit_output = write_parallax_mesh_audit(audit, report_path)
        audit_elapsed = time.perf_counter() - audit_t0
        print(f"[preprocess] audit done in {audit_elapsed:.3f}s", flush=True)
        print(f"[preprocess] wrote audit report {audit_output}", flush=True)

    total_elapsed = time.perf_counter() - t0
    product_summary = {
        "backend": args.backend,
        "mesh_layout": args.mesh_layout,
        "mesh": _mesh_product_summary(output_mesh),
        "reports": {
            "mesh_generation": mesh_report,
            "audit": _audit_summary(audit, audit_output),
        },
        "timings_s": {
            "mesh_generation": mesh_elapsed,
            "audit": audit_elapsed,
            "total": total_elapsed,
        },
    }
    print("[preprocess] product summary", flush=True)
    print(_format_product_summary(product_summary), flush=True)
    return 0 if audit is None or bool(audit.get("ok", audit.get("passed", False))) else 1


def _resolve_params_path(args: argparse.Namespace) -> Path:
    if args.params is not None and args.namelist is not None:
        raise SystemExit("pass either a positional namelist or --params, not both")
    path = args.params if args.params is not None else args.namelist
    if path is None:
        path = Path("params_in.txt")
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"namelist not found: {path}")
    return path


def _resolve_output_mesh(args: argparse.Namespace, params_path: Path) -> Path:
    if args.output_mesh is not None:
        return Path(args.output_mesh)
    return params_path.parent / "mesh.nc"


def _resolve_equilibrium_path(args: argparse.Namespace, params_path: Path) -> Path:
    if args.equilibrium is not None:
        path = Path(args.equilibrium)
    else:
        run = read_run_config(params_path)
        path = Path(run.numerical_equilibrium.path_to_netcdf)
        if not path.is_absolute():
            path = params_path.parent / path
        if path.is_dir() and run.numerical_equilibrium.equilibrium_case:
            path = path / f"{run.numerical_equilibrium.equilibrium_case}.nc"
        if path.suffix == "" and run.numerical_equilibrium.equilibrium_case and not path.exists():
            path = path.with_suffix(".nc")
    if args.equilibrium is not None and not path.is_absolute():
        path = params_path.parent / path
    if not path.exists():
        raise SystemExit(
            "equilibrium file not found: "
            f"{path}. Pass --equilibrium or set equi_numerical_params.path_to_netcdf."
        )
    return path


def _preflight_phi_sharding(params_path: Path) -> None:
    groups = read_namelist_subset(params_path)
    mesh_group = groups.get("params_mesh", {})
    parallel_group = groups.get("params_parallelization", {})
    n_phi = int(mesh_group.get("n_points_phi", 1))
    n_procs_phi = int(parallel_group.get("n_procs_phi", 1))
    if n_procs_phi <= 1:
        return
    if n_procs_phi <= 0:
        raise SystemExit(f"params_parallelization.n_procs_phi must be positive; got {n_procs_phi}")
    if n_phi % n_procs_phi != 0:
        raise SystemExit(
            "current JAX phi sharding requires params_mesh.n_points_phi divisible by "
            "params_parallelization.n_procs_phi; "
            f"got n_points_phi={n_phi}, n_procs_phi={n_procs_phi}"
        )
    local_phi = n_phi // n_procs_phi
    halo = int(PHI_STATIC_RHS_HALO_WIDTH)
    window_phi = local_phi + 2 * halo
    amplification = float(window_phi) / float(local_phi)
    if local_phi < halo:
        raise SystemExit(
            "invalid phi sharding for current static RHS halo: "
            f"local_phi={local_phi} is smaller than halo_width={halo}. "
            f"Use fewer phi partitions or increase n_points_phi."
        )
    message = (
        "[preprocess] phi sharding preflight: "
        f"n_phi={n_phi} n_procs_phi={n_procs_phi} local_phi={local_phi} "
        f"halo_width={halo} window_phi={window_phi} halo_amplification={amplification:.3g}x"
    )
    if local_phi < PHI_SHARDING_RECOMMENDED_LOCAL_PHI:
        print(
            f"{message} WARNING: local_phi is below the recommended "
            f"{PHI_SHARDING_RECOMMENDED_LOCAL_PHI}; phi halo overhead and temporary memory may be high.",
            flush=True,
        )
    else:
        print(message, flush=True)


def _mesh_product_summary(path: Path) -> dict[str, Any]:
    from netCDF4 import Dataset

    mesh_path = Path(path)
    out: dict[str, Any] = {
        "path": str(mesh_path),
        "size_bytes": mesh_path.stat().st_size if mesh_path.exists() else None,
    }
    with Dataset(mesh_path) as mesh:
        out["dimensions"] = {
            "n_phi": int(mesh.dimensions["dim_phi"].size),
            "n_rz": int(mesh.dimensions["dim_RZ"].size),
            "n_vp": _group_dimension_size(mesh, "vp_grid", "dim_vp_grid"),
            "n_mu": _group_dimension_size(mesh, "mu_grid", "dim_mu_grid"),
        }
        if "multigrid" in mesh.groups:
            level = mesh["multigrid"]["multigrid_plane001"]["mesh_lvl_001"]
            out["topology"] = {
                "n_points": int(level.dimensions["n_points"].size),
                "n_inner": int(level.dimensions["n_points_inner"].size),
                "n_boundary": int(level.dimensions["n_points_boundary"].size),
                "n_ghost": int(level.dimensions["n_points_ghost"].size),
            }
        if "map_matrices" in mesh.groups:
            out["map_matrices"] = {
                name: {
                    "rows": int(group.dimensions["dimi"].size) - 1,
                    "nnz": int(group.dimensions["nnz"].size),
                }
                for name, group in mesh["map_matrices"].groups.items()
            }
        if "magnetic_field" in mesh.groups:
            magnetic = mesh["magnetic_field"]
            out["magnetic_field"] = {
                "variables": sorted(magnetic.variables.keys()),
                "absB_max": float(magnetic.getncattr("absB_max")) if "absB_max" in magnetic.ncattrs() else None,
            }
    return out


def _group_dimension_size(mesh, group_name: str, dimension_name: str) -> int | None:
    if group_name not in mesh.groups:
        return None
    group = mesh[group_name]
    if dimension_name not in group.dimensions:
        return None
    return int(group.dimensions[dimension_name].size)


def _audit_summary(audit: dict[str, Any] | None, output: Path | None) -> dict[str, Any]:
    if audit is None:
        return {"enabled": False}
    return {
        "enabled": True,
        "passed": bool(audit.get("ok", audit.get("passed", False))),
        "path": None if output is None else str(output),
        "failed_fields": audit.get("failed_fields", []),
    }


def _format_product_summary(summary: dict[str, Any]) -> str:
    mesh = summary["mesh"]
    reports = summary["reports"]
    timings = summary["timings_s"]

    dims = mesh.get("dimensions", {})
    topology = mesh.get("topology", {})
    magnetic = mesh.get("magnetic_field", {})
    lines = [
        f"  Backend: {summary['backend']}",
        f"  Mesh layout: {summary.get('mesh_layout', 'legacy')}",
        "  Timings:",
        f"    mesh generation: {_format_seconds(timings.get('mesh_generation'))}",
        f"    audit: {_format_seconds(timings.get('audit'))}",
        f"    total: {_format_seconds(timings.get('total'))}",
        "  Mesh:",
        f"    path: {mesh.get('path')}",
        f"    size: {_format_bytes(mesh.get('size_bytes'))}",
        (
            "    dimensions: "
            f"n_phi={dims.get('n_phi')} n_rz={dims.get('n_rz')} "
            f"n_vp={dims.get('n_vp')} n_mu={dims.get('n_mu')}"
        ),
        (
            "    topology: "
            f"points={topology.get('n_points')} inner={topology.get('n_inner')} "
            f"boundary={topology.get('n_boundary')} ghost={topology.get('n_ghost')}"
        ),
        f"    absB_max: {_format_float(magnetic.get('absB_max'))}",
        "    map matrices:",
    ]
    for name, map_summary in sorted(mesh.get("map_matrices", {}).items()):
        lines.append(
            f"      {name}: rows={map_summary.get('rows')} nnz={map_summary.get('nnz')}"
        )

    audit = reports["audit"]
    lines.append("  Audit:")
    if not audit.get("enabled"):
        lines.append("    enabled: no")
    else:
        failed = audit.get("failed_fields") or []
        lines.extend(
            [
                "    enabled: yes",
                f"    passed: {str(bool(audit.get('passed'))).lower()}",
                f"    report: {audit.get('path')}",
                f"    failed fields: {', '.join(failed) if failed else 'none'}",
            ]
        )
    return "\n".join(lines)


def _format_seconds(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}s"


def _format_bytes(value: Any) -> str:
    if value is None:
        return "n/a"
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024.0 or unit == "GiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{int(value)} B"


def _format_float(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.12g}"


if __name__ == "__main__":
    raise SystemExit(main())
