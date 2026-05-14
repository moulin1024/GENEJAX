#!/usr/bin/env python3
"""Synthetic MMS audit for the CPU field-equation solver."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import h5py
import jax
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from paccx_py.equilibrium_adapter import equilibrium_mesh_as_paccx_mesh
from paccx_py.field_eq import BND_TYPE_DIRICHLET_ZERO, BND_TYPE_NEUMANN, build_paccx_system
from vlasov.initialization import load_config, load_device_restart_h5
from vlasov.timestep.field_eq import solve_csr_pyamg_fgmres

jax.config.update("jax_enable_x64", True)

ALPHA = 4.3
BETA = 3.7
GAMMA = 0.41
CO_BASE = 1.35
CO_AX = 1.7
CO_BY = 2.1
CO_AMP = 0.18
XI_BASE = 0.95
XI_AX = 1.3
XI_BY = 1.9
XI_AMP1 = 0.10
XI_AMP2 = 0.06


def point_coordinates(mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    x = float(mesh.xmin) + (np.asarray(mesh.cart_i, dtype=np.float64) - 1.0) * float(mesh.spacing_f)
    y = float(mesh.ymin) + (np.asarray(mesh.cart_j, dtype=np.float64) - 1.0) * float(mesh.spacing_f)
    return x, y


def u_exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 1.0 + np.cos(ALPHA * x + GAMMA) * np.cos(BETA * y - GAMMA)


def grad_u_exact(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ux = -ALPHA * np.sin(ALPHA * x + GAMMA) * np.cos(BETA * y - GAMMA)
    uy = -BETA * np.cos(ALPHA * x + GAMMA) * np.sin(BETA * y - GAMMA)
    return ux, uy


def lap_u_exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return -(ALPHA**2 + BETA**2) * np.cos(ALPHA * x + GAMMA) * np.cos(BETA * y - GAMMA)


def co_exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return CO_BASE + CO_AMP * np.cos(CO_AX * x - 0.4) * np.sin(CO_BY * y + 0.2)


def grad_co_exact(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cx = -CO_AMP * CO_AX * np.sin(CO_AX * x - 0.4) * np.sin(CO_BY * y + 0.2)
    cy = CO_AMP * CO_BY * np.cos(CO_AX * x - 0.4) * np.cos(CO_BY * y + 0.2)
    return cx, cy


def xi_exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return XI_BASE + XI_AMP1 * np.sin(XI_AX * x + 0.1) + XI_AMP2 * np.cos(XI_BY * y - 0.3)


def source_exact(x: np.ndarray, y: np.ndarray, lambda_value: float) -> np.ndarray:
    ux, uy = grad_u_exact(x, y)
    co = co_exact(x, y)
    cx, cy = grad_co_exact(x, y)
    diffusion = cx * ux + cy * uy + co * lap_u_exact(x, y)
    return -xi_exact(x, y) * diffusion + float(lambda_value) * u_exact(x, y)


def boundary_neumann_values(system: Any, mesh: Any, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    bnd0 = np.asarray(mesh.boundary_indices, dtype=np.int64) - 1
    ux, uy = grad_u_exact(x[bnd0], y[bnd0])
    nbx = np.asarray(system.bnd_nbx, dtype=np.float64)
    nby = np.asarray(system.bnd_nby, dtype=np.float64)
    norm = np.maximum(np.hypot(nbx, nby), 1.0e-300)
    return ux * nbx / norm + uy * nby / norm


def build_mms_system(mesh: Any, *, boundary: str, lambda_value: float) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    x, y = point_coordinates(mesh)
    exact = u_exact(x, y)
    inner0 = np.asarray(mesh.inner_indices, dtype=np.int64) - 1
    bnd0 = np.asarray(mesh.boundary_indices, dtype=np.int64) - 1
    co = co_exact(x, y)
    xi = xi_exact(x[inner0], y[inner0])
    lambda_inner = np.full(mesh.n_points_inner, float(lambda_value), dtype=np.float64)
    source = np.zeros(mesh.n_points, dtype=np.float64)
    source[inner0] = source_exact(x[inner0], y[inner0], float(lambda_value))
    if boundary == "dirichlet":
        bnd_type = np.full(mesh.n_points_boundary, BND_TYPE_DIRICHLET_ZERO, dtype=np.int32)
        bnd_values = exact[bnd0]
    elif boundary == "neumann":
        bnd_type = np.full(mesh.n_points_boundary, BND_TYPE_NEUMANN, dtype=np.int32)
        bnd_values = np.zeros(mesh.n_points_boundary, dtype=np.float64)
    else:
        raise ValueError("boundary must be 'dirichlet' or 'neumann'")
    system = build_paccx_system(
        mesh,
        co=co,
        xi=xi,
        lambda_=lambda_inner,
        source=source,
        bnd_type_per_row=bnd_type,
        bnd_value_per_row=bnd_values,
    )
    if boundary == "neumann":
        bnd_values = boundary_neumann_values(system, mesh, x, y)
        system = build_paccx_system(
            mesh,
            co=co,
            xi=xi,
            lambda_=lambda_inner,
            source=source,
            bnd_type_per_row=bnd_type,
            bnd_value_per_row=bnd_values,
        )
    return system, exact, x, y


def run(args: argparse.Namespace) -> dict[str, Any]:
    config = load_config(args.config)
    restart = args.restart or config.output_h5
    if not restart.is_absolute() and not restart.exists():
        restart = args.config.parent / restart
    init = load_device_restart_h5(restart, config)
    mesh = equilibrium_mesh_as_paccx_mesh(init.mesh)
    system, exact, x, y = build_mms_system(mesh, boundary=args.boundary, lambda_value=args.lambda_value)
    result = solve_csr_pyamg_fgmres(
        system.A.tocsr(),
        system.b,
        amg=args.amg,
        tol=float(args.tol),
        maxiter=int(args.maxiter),
        restart=int(args.restart_krylov),
    )
    solution = result.solution
    residual = system.A @ solution - system.b
    exact_residual = system.A @ exact - system.b
    inner0 = np.asarray(mesh.inner_indices, dtype=np.int64) - 1
    boundary0 = np.asarray(mesh.boundary_indices, dtype=np.int64) - 1
    error = solution - exact
    ref_inner = max(float(np.sqrt(np.mean(exact[inner0] ** 2))), 1.0e-300)
    metrics = {
        "schema": "genejax.field_eq_mms_audit.v1",
        "backend": "cpu-pyamg",
        "boundary": args.boundary,
        "amg": args.amg,
        "n_points": int(mesh.n_points),
        "n_inner": int(mesh.n_points_inner),
        "n_boundary": int(mesh.n_points_boundary),
        "n_ghost": int(mesh.n_points_ghost),
        "spacing": float(mesh.spacing_f),
        "matrix_nnz": int(system.A.nnz),
        "solve_info": int(result.info),
        "solve_time_s": float(result.elapsed_s),
        "solve_residual_norm": float(result.residual_norm),
        "solve_relative_residual": float(result.relative_residual),
        "exact_residual_linf_inner": float(np.max(np.abs(exact_residual[inner0]))),
        "solution_error_l2_rms_inner": float(np.sqrt(np.mean(error[inner0] ** 2))),
        "solution_error_relative_l2_rms_inner": float(np.sqrt(np.mean(error[inner0] ** 2)) / ref_inner),
        "solution_error_linf_inner": float(np.max(np.abs(error[inner0]))),
        "solution_error_linf_boundary": float(np.max(np.abs(error[boundary0]))),
        "solution_error_linf_all": float(np.max(np.abs(error))),
        "residual_linf_all": float(np.max(np.abs(residual))),
    }
    if args.output is not None:
        output = args.output if args.output.is_absolute() else args.config.parent / args.output
        if not args.output.is_absolute() and args.output.parent != Path(".") and args.output.parent.exists():
            output = args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(output, "w") as h5:
            for key, value in metrics.items():
                h5.attrs[key] = value
            h5.create_dataset("x", data=x)
            h5.create_dataset("y", data=y)
            h5.create_dataset("solution", data=solution)
            h5.create_dataset("exact", data=exact)
            h5.create_dataset("error", data=error)
            h5.create_dataset("rhs", data=system.b)
            h5.create_dataset("residual", data=residual)
            h5.create_dataset("pinfo", data=np.asarray(mesh.pinfo, dtype=np.int32))
            h5.create_dataset("inner_indices", data=np.asarray(mesh.inner_indices, dtype=np.int32))
            h5.create_dataset("boundary_indices", data=np.asarray(mesh.boundary_indices, dtype=np.int32))
            h5.create_dataset("ghost_indices", data=np.asarray(mesh.ghost_indices, dtype=np.int32))
        metrics["output"] = str(output)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--restart", type=Path, default=None)
    parser.add_argument("--boundary", choices=("dirichlet", "neumann"), default="dirichlet")
    parser.add_argument("--lambda-value", type=float, default=5.0)
    parser.add_argument("--amg", choices=("smoothed_aggregation", "ruge_stuben"), default="smoothed_aggregation")
    parser.add_argument("--tol", type=float, default=1.0e-10)
    parser.add_argument("--maxiter", type=int, default=200)
    parser.add_argument("--restart-krylov", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("field_eq_mms_audit.h5"))
    args = parser.parse_args()
    metrics = run(args)
    print(json.dumps(metrics, indent=2))
    return 0 if int(metrics["solve_info"]) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
