#!/usr/bin/env python3
"""Run equilibrium-domain, field-line mapping, and field-equation solve from JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import jax
from scipy import sparse

from equilibria.domain import build_equilibrium_domain, plot_domain, write_domain_h5
from equilibria.fieldline_mapping import (
    build_lagrange_mapping,
    interpolation_order_from_mapping_order,
    load_domain,
    load_equilibrium_field,
    plot_mapping,
    trace_rk4,
    write_mapping_h5,
)
from paccx_py.equilibrium_adapter import load_equilibrium_domain_as_paccx_mesh
from paccx_py.equilibrium_mask_smoke import (
    co_exact,
    plot_solution,
    solve_with_paccx_style_amg,
    source_exact,
    u_exact,
    xi_exact,
)
from paccx_py.field_eq import BND_TYPE_DIRICHLET_ZERO, BND_TYPE_NEUMANN, build_paccx_system


def _as_path(value: str | Path, *, base: Path | None = None) -> Path:
    path = Path(value)
    if path.is_absolute() or base is None:
        return path
    return base / path


def _section(config: dict[str, Any], name: str) -> dict[str, Any]:
    value = config.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name!r} must be a JSON object")
    return value


def _load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return config


def run_domain(config: dict[str, Any], *, cwd: Path) -> tuple[Path, dict[str, Any]]:
    domain_cfg = _section(config, "domain")
    equilibrium = _as_path(config.get("equilibrium", "data/tcv/TCV-X21.nc"), base=cwd)
    output_h5 = _as_path(domain_cfg.get("output_h5", "equilibrium_domain.h5"), base=cwd)
    plot_path = domain_cfg.get("plot", "equilibrium_domain.png")
    spacing = float(domain_cfg.get("spacing", config.get("spacing", 0.001)))
    ghost_layers = int(domain_cfg.get("ghost_layers", 2))
    require_vessel = bool(domain_cfg.get("require_vessel", True))

    domain = build_equilibrium_domain(
        equilibrium,
        spacing=spacing,
        ghost_layers=ghost_layers,
        require_vessel=require_vessel,
    )
    write_domain_h5(output_h5, domain)
    result: dict[str, Any] = {"domain": str(output_h5), **dict(domain["metadata"])}
    if plot_path:
        plot_output = _as_path(plot_path, base=cwd)
        plot_domain(plot_output, domain)
        result["plot"] = str(plot_output)
    return output_h5, result


def run_fieldline_mapping(config: dict[str, Any], *, cwd: Path, domain_h5: Path) -> dict[str, Any]:
    mapping_cfg = _section(config, "fieldline_mapping")
    if not bool(mapping_cfg.get("enabled", True)):
        return {"enabled": False}

    equilibrium = _as_path(config.get("equilibrium", "data/tcv/TCV-X21.nc"), base=cwd)
    output_h5 = _as_path(mapping_cfg.get("output_h5", "fieldline_mapping.h5"), base=cwd)
    plot_path = mapping_cfg.get("plot", "fieldline_mapping.png")
    dphi = float(mapping_cfg.get("dphi", 2.0 * np.pi / 64.0))
    steps = int(mapping_cfg.get("steps", 1))
    poloidal_field_factor = float(mapping_cfg.get("poloidal_field_factor", 1.0))
    field_interpolation_order = int(mapping_cfg.get("field_interpolation_order", 3))
    mapping_order = int(mapping_cfg.get("mapping_order", 2))
    matrix_build_backend = str(mapping_cfg.get("matrix_build", "jax"))
    interpolation_order = int(mapping_cfg.get("interpolation_order", interpolation_order_from_mapping_order(mapping_order)))

    domain = load_domain(domain_h5)
    field = load_equilibrium_field(equilibrium, poloidal_field_factor=poloidal_field_factor)
    trace = trace_rk4(
        domain,
        field,
        dphi=dphi,
        n_steps=steps,
        field_interpolation_order=field_interpolation_order,
    )
    matrix = build_lagrange_mapping(
        domain,
        trace,
        interpolation_order=interpolation_order,
        matrix_build_backend=matrix_build_backend,
    )
    row_sums = np.asarray(matrix.sum(axis=1)).ravel()
    row_nnz = np.diff(matrix.indptr)
    displacement = np.hypot(trace.target_r - trace.source_r, trace.target_z - trace.source_z)
    metadata: dict[str, Any] = {
        "source_equilibrium": str(equilibrium),
        "source_domain": str(domain_h5),
        "dphi": dphi,
        "steps": steps,
        "method": "jax-rk4",
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(device) for device in jax.devices()],
        "matrix_build_backend": matrix_build_backend,
        "field_interpolation": f"jax-lagrange-order-{field_interpolation_order}",
        "field_interpolation_order": field_interpolation_order,
        "mapping_order": mapping_order,
        "interpolation": f"lagrange-order-{interpolation_order}-active-with-nearest-fallback",
        "interpolation_order": interpolation_order,
        "nrow": int(matrix.shape[0]),
        "ncol": int(matrix.shape[1]),
        "nnz": int(matrix.nnz),
        "empty_rows": int(np.count_nonzero(row_nnz == 0)),
        "row_sum_min": float(np.min(row_sums)) if row_sums.size else 0.0,
        "row_sum_max": float(np.max(row_sums)) if row_sums.size else 0.0,
        "arclength_min": float(np.min(trace.arclength)) if trace.arclength.size else 0.0,
        "arclength_max": float(np.max(trace.arclength)) if trace.arclength.size else 0.0,
        "displacement_min": float(np.min(displacement)) if displacement.size else 0.0,
        "displacement_max": float(np.max(displacement)) if displacement.size else 0.0,
    }
    write_mapping_h5(output_h5, domain, trace, matrix, metadata)
    result = {"output": str(output_h5), **metadata}
    if plot_path:
        plot_output = _as_path(plot_path, base=cwd)
        plot_mapping(
            output_h5,
            plot_output,
            deformation_scale=float(mapping_cfg.get("plot_deformation_scale", 1.0)),
        )
        result["plot"] = str(plot_output)
    return result


def run_field_equation(config: dict[str, Any], *, cwd: Path, domain_h5: Path) -> dict[str, Any]:
    field_cfg = _section(config, "field_equation")
    if not bool(field_cfg.get("enabled", True)):
        return {"enabled": False}

    mesh = load_equilibrium_domain_as_paccx_mesh(domain_h5)
    x_all = float(mesh.xmin) + (np.asarray(mesh.cart_i, dtype=np.float64) - 1.0) * float(mesh.spacing_f)
    y_all = float(mesh.ymin) + (np.asarray(mesh.cart_j, dtype=np.float64) - 1.0) * float(mesh.spacing_f)
    bc = str(field_cfg.get("bc", "dirichlet-zero"))
    if bc == "dirichlet-zero":
        bnd_type_value = BND_TYPE_DIRICHLET_ZERO
    elif bc == "neumann-zero":
        bnd_type_value = BND_TYPE_NEUMANN
    else:
        raise ValueError("field_equation.bc must be 'dirichlet-zero' or 'neumann-zero'")

    problem = str(field_cfg.get("problem", "mms"))
    exact = None
    if problem == "mms":
        if bc != "dirichlet-zero":
            raise ValueError("field_equation.problem='mms' requires bc='dirichlet-zero'")
        exact = u_exact(x_all, y_all)
        co = co_exact(x_all, y_all)
        inner0 = mesh.inner_indices.astype(np.int64) - 1
        xi = xi_exact(x_all[inner0], y_all[inner0])
        lam = np.full(mesh.n_points_inner, float(field_cfg.get("lambda_value", 5.0)), dtype=np.float64)
        source = source_exact(x_all, y_all)
        bnd_value = exact[mesh.boundary_indices.astype(np.int64) - 1]
    elif problem == "constant":
        co = np.full(mesh.n_points, float(field_cfg.get("co", 1.0)), dtype=np.float64)
        xi = np.full(mesh.n_points_inner, float(field_cfg.get("xi", 1.0)), dtype=np.float64)
        lam = np.full(mesh.n_points_inner, float(field_cfg.get("lambda_value", 1.0)), dtype=np.float64)
        source = np.full(mesh.n_points, float(field_cfg.get("source", 1.0)), dtype=np.float64)
        bnd_value = np.zeros(mesh.n_points_boundary, dtype=np.float64)
    else:
        raise ValueError("field_equation.problem must be 'mms' or 'constant'")

    system = build_paccx_system(
        mesh,
        co=co,
        xi=xi,
        lambda_=lam,
        source=source,
        bnd_type_per_row=np.full(mesh.n_points_boundary, bnd_type_value, dtype=np.int32),
        bnd_value_per_row=bnd_value,
    )
    system_output = _as_path(field_cfg.get("system_output", "equilibrium_paccx_system.npz"), base=cwd)
    sparse.save_npz(system_output, system.A.tocsr())
    result: dict[str, Any] = {
        "mesh": str(domain_h5),
        "system_output": str(system_output),
        "problem": problem,
        "bc": bc,
        "n_points": int(mesh.n_points),
        "n_inner": int(mesh.n_points_inner),
        "n_boundary": int(mesh.n_points_boundary),
        "n_ghost": int(mesh.n_points_ghost),
        "spacing": float(mesh.spacing_f),
        "matrix_shape": [int(system.A.shape[0]), int(system.A.shape[1])],
        "matrix_nnz": int(system.A.nnz),
    }
    if not bool(field_cfg.get("solve", True)):
        return result

    solution, solve_stats = solve_with_paccx_style_amg(
        system.A.tocsr(),
        system.b,
        tol=float(field_cfg.get("tol", 1.0e-8)),
        maxiter=int(field_cfg.get("maxiter", 400)),
        print_convergence=bool(field_cfg.get("print_convergence", False)),
        convergence_every=int(field_cfg.get("convergence_every", 10)),
    )
    solution_output = _as_path(field_cfg.get("solution_output", "equilibrium_paccx_solution.npz"), base=cwd)
    np.savez_compressed(
        solution_output,
        solution=solution,
        rhs=system.b,
        residual=system.b - system.A @ solution,
        exact=np.asarray([] if exact is None else exact, dtype=np.float64),
        error=np.asarray([] if exact is None else solution - exact, dtype=np.float64),
        cart_i=mesh.cart_i,
        cart_j=mesh.cart_j,
        pinfo=mesh.pinfo,
        inner_indices=mesh.inner_indices,
        boundary_indices=mesh.boundary_indices,
        ghost_indices=mesh.ghost_indices,
        spacing=np.float64(mesh.spacing_f),
        xmin=np.float64(mesh.xmin),
        ymin=np.float64(mesh.ymin),
        nx_f=np.int32(mesh.nx_f),
        ny_f=np.int32(mesh.ny_f),
    )
    result.update(solve_stats)
    result["solution_output"] = str(solution_output)
    if exact is not None:
        error = solution - exact
        inner0 = mesh.inner_indices.astype(np.int64) - 1
        ref_inner = max(float(np.sqrt(np.mean(exact[inner0] ** 2))), 1.0e-300)
        result.update(
            {
                "error_l2_rms_inner": float(np.sqrt(np.mean(error[inner0] ** 2))),
                "error_relative_l2_rms_inner": float(np.sqrt(np.mean(error[inner0] ** 2)) / ref_inner),
                "error_linf_inner": float(np.max(np.abs(error[inner0]))),
                "error_linf_all": float(np.max(np.abs(error))),
            }
        )
    plot_path = field_cfg.get("plot", "equilibrium_paccx_solution.png")
    if plot_path:
        plot_output = _as_path(plot_path, base=cwd)
        plot_solution(mesh, solution, plot_output, exact=exact)
        result["plot"] = str(plot_output)
    return result


def run_pipeline(config_path: Path, *, cwd: Path) -> dict[str, Any]:
    config = _load_config(config_path)
    domain_h5, domain_result = run_domain(config, cwd=cwd)
    mapping_result = run_fieldline_mapping(config, cwd=cwd, domain_h5=domain_h5)
    field_result = run_field_equation(config, cwd=cwd, domain_h5=domain_h5)
    return {
        "config": str(config_path),
        "domain": domain_result,
        "fieldline_mapping": mapping_result,
        "field_equation": field_result,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("equilibria/field_pipeline_config.example.json"))
    parser.add_argument("--summary", type=Path, default=Path("field_pipeline_summary.json"))
    args = parser.parse_args()

    summary = run_pipeline(args.config, cwd=Path.cwd())
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({**summary, "summary": str(args.summary)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
