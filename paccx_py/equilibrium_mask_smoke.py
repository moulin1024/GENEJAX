#!/usr/bin/env python3
"""Assemble a simple paccx-style field equation on an equilibrium mask mesh."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyamg
from scipy import sparse
from scipy.sparse.linalg import LinearOperator

from paccx_py.equilibrium_adapter import load_equilibrium_domain_as_paccx_mesh
from paccx_py.field_eq import BND_TYPE_DIRICHLET_ZERO, BND_TYPE_NEUMANN, build_paccx_system

ALPHA = 4.3
BETA = 3.7
GAMMA = 0.41
MMS_LAMBDA = 5.0
CO_BASE = 1.35
CO_AX = 1.7
CO_BY = 2.1
CO_AMP = 0.18
XI_BASE = 0.95
XI_AX = 1.3
XI_BY = 1.9
XI_AMP1 = 0.10
XI_AMP2 = 0.06


def point_coordinates(mesh) -> tuple[np.ndarray, np.ndarray]:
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


def source_exact(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    ux, uy = grad_u_exact(x, y)
    co = co_exact(x, y)
    cx, cy = grad_co_exact(x, y)
    diffusion = cx * ux + cy * uy + co * lap_u_exact(x, y)
    return -xi_exact(x, y) * diffusion + MMS_LAMBDA * u_exact(x, y)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, default=Path("equilibrium_domain.h5"))
    parser.add_argument("--output", type=Path, default=Path("equilibrium_paccx_system.npz"))
    parser.add_argument("--bc", choices=("dirichlet-zero", "neumann-zero"), default="dirichlet-zero")
    parser.add_argument("--co", type=float, default=1.0)
    parser.add_argument("--xi", type=float, default=1.0)
    parser.add_argument("--lambda-value", type=float, default=1.0)
    parser.add_argument("--source", type=float, default=1.0)
    parser.add_argument("--mms", action="store_true", help="Use a manufactured solution and output error metrics/fields.")
    parser.add_argument("--solve", action="store_true")
    parser.add_argument("--tol", type=float, default=1.0e-8)
    parser.add_argument("--maxiter", type=int, default=400)
    parser.add_argument("--print-convergence", action="store_true")
    parser.add_argument("--convergence-every", type=int, default=10)
    parser.add_argument("--solution-output", type=Path, default=Path("equilibrium_paccx_solution.npz"))
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--plot-output", type=Path, default=Path("equilibrium_paccx_solution.png"))
    return parser.parse_args()


class StreamingResiduals(list):
    def __init__(self, *, every: int, enabled: bool) -> None:
        super().__init__()
        self.every = max(int(every), 1)
        self.enabled = bool(enabled)
        self.t0 = time.perf_counter()

    def append(self, value):  # type: ignore[override]
        super().append(value)
        if not self.enabled:
            return
        i = len(self) - 1
        if i == 0 or i % self.every == 0:
            elapsed = time.perf_counter() - self.t0
            print(f"    iter={i:5d}  residual={float(value):.12e}  elapsed={elapsed:8.3f}s", flush=True)


def build_sa_amg_preconditioner(A: sparse.csr_matrix) -> tuple[LinearOperator, dict[str, float | int]]:
    t0 = time.perf_counter()
    ml = pyamg.smoothed_aggregation_solver(A.tocsr())
    setup_time = time.perf_counter() - t0
    return ml.aspreconditioner(cycle="V"), {
        "amg_setup_time_s": float(setup_time),
        "amg_levels": int(len(ml.levels)),
        "amg_operator_complexity": float(ml.operator_complexity()),
        "amg_grid_complexity": float(ml.grid_complexity()),
    }


def solve_with_paccx_style_amg(
    A: sparse.csr_matrix,
    b: np.ndarray,
    *,
    tol: float,
    maxiter: int,
    print_convergence: bool,
    convergence_every: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    M, amg_stats = build_sa_amg_preconditioner(A)
    residuals = StreamingResiduals(every=convergence_every, enabled=print_convergence)
    t0 = time.perf_counter()
    x, info = pyamg.krylov.bicgstab(A, b, M=M, tol=float(tol), maxiter=int(maxiter), residuals=residuals)
    solve_time = time.perf_counter() - t0
    relres = float(np.linalg.norm(b - A @ x) / max(np.linalg.norm(b), 1.0e-300))
    history = [float(v) for v in residuals if np.isfinite(v)]
    stats = {
        "solver": "BiCGSTAB + SA-AMG",
        "info": int(info),
        "iterations": max(len(history) - 1, 0),
        "relative_residual": relres,
        "solve_time_s": float(solve_time),
        **amg_stats,
    }
    return np.asarray(x, dtype=np.float64), stats


def scatter_to_grid(mesh, values: np.ndarray, *, fill_value=np.nan) -> np.ndarray:
    field = np.full((int(mesh.nx_f), int(mesh.ny_f)), fill_value, dtype=np.float64)
    ii = np.asarray(mesh.cart_i, dtype=np.int64) - 1
    jj = np.asarray(mesh.cart_j, dtype=np.int64) - 1
    field[ii, jj] = np.asarray(values, dtype=np.float64)
    return field


def plot_solution(mesh, solution: np.ndarray, path: Path, *, exact: np.ndarray | None = None) -> None:
    import os
    import tempfile

    cache_root = Path(os.environ.get("GENEJAX_MPL_CACHE", tempfile.gettempdir())) / "genejax_mpl_cache"
    (cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
    (cache_root / "xdg").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))

    import matplotlib.pyplot as plt

    panels: list[tuple[str, np.ndarray, str]] = [("Solution", scatter_to_grid(mesh, solution).T, "viridis")]
    if exact is not None:
        error = np.asarray(solution, dtype=np.float64) - np.asarray(exact, dtype=np.float64)
        inner_error = np.full(mesh.n_points, np.nan, dtype=np.float64)
        inner_error[np.asarray(mesh.inner_indices, dtype=np.int64) - 1] = error[np.asarray(mesh.inner_indices, dtype=np.int64) - 1]
        panels.append(("Exact", scatter_to_grid(mesh, exact).T, "viridis"))
        panels.append(("Inner Error", scatter_to_grid(mesh, inner_error).T, "coolwarm"))
    extent = [
        float(mesh.xmin),
        float(mesh.xmin + (mesh.nx_f - 1) * mesh.spacing_f),
        float(mesh.ymin),
        float(mesh.ymin + (mesh.ny_f - 1) * mesh.spacing_f),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(5.1 * len(panels), 5.8), dpi=180, constrained_layout=True)
    axes_array = np.atleast_1d(axes)
    for ax, (title, field, cmap) in zip(axes_array, panels):
        if title == "Inner Error":
            finite = field[np.isfinite(field)]
            vmax = float(np.max(np.abs(finite))) if finite.size else 1.0
            im = ax.imshow(field, origin="lower", extent=extent, aspect="equal", cmap=cmap, vmin=-vmax, vmax=vmax)
        else:
            im = ax.imshow(field, origin="lower", extent=extent, aspect="equal", cmap=cmap)
        fig.colorbar(im, ax=ax, shrink=0.84, format="%.2e")
        ax.set_title(title)
        ax.set_xlabel("R")
        ax.set_ylabel("Z")
    fig.suptitle("PAccX-style solution on equilibrium mask")
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    mesh = load_equilibrium_domain_as_paccx_mesh(args.mesh)
    bnd_type_value = BND_TYPE_DIRICHLET_ZERO if args.bc == "dirichlet-zero" else BND_TYPE_NEUMANN
    x_all, y_all = point_coordinates(mesh)
    exact = None
    if args.mms:
        if args.bc != "dirichlet-zero":
            raise SystemExit("--mms currently supports --bc dirichlet-zero, with exact values on boundary rows.")
        exact = u_exact(x_all, y_all)
        co = co_exact(x_all, y_all)
        inner0 = mesh.inner_indices.astype(np.int64) - 1
        xi = xi_exact(x_all[inner0], y_all[inner0])
        lam = np.full(mesh.n_points_inner, MMS_LAMBDA, dtype=np.float64)
        source = source_exact(x_all, y_all)
        bnd_value = exact[mesh.boundary_indices.astype(np.int64) - 1]
    else:
        co = np.full(mesh.n_points, float(args.co), dtype=np.float64)
        xi = np.full(mesh.n_points_inner, float(args.xi), dtype=np.float64)
        lam = np.full(mesh.n_points_inner, float(args.lambda_value), dtype=np.float64)
        source = np.full(mesh.n_points, float(args.source), dtype=np.float64)
        bnd_value = np.zeros(mesh.n_points_boundary, dtype=np.float64)
    system = build_paccx_system(
        mesh,
        co=co,
        xi=xi,
        lambda_=lam,
        source=source,
        bnd_type_per_row=np.full(mesh.n_points_boundary, bnd_type_value, dtype=np.int32),
        bnd_value_per_row=bnd_value,
    )
    sparse.save_npz(args.output, system.A.tocsr())
    payload = {
        "mesh": str(args.mesh),
        "output": str(args.output),
        "n_points": int(mesh.n_points),
        "n_inner": int(mesh.n_points_inner),
        "n_boundary": int(mesh.n_points_boundary),
        "n_ghost": int(mesh.n_points_ghost),
        "spacing": float(mesh.spacing_f),
        "matrix_shape": [int(system.A.shape[0]), int(system.A.shape[1])],
        "matrix_nnz": int(system.A.nnz),
        "bc": args.bc,
    }
    if args.mms:
        payload["problem"] = "paccx mask MMS"
    if args.solve:
        solution, solve_stats = solve_with_paccx_style_amg(
            system.A.tocsr(),
            system.b,
            tol=float(args.tol),
            maxiter=int(args.maxiter),
            print_convergence=bool(args.print_convergence),
            convergence_every=int(args.convergence_every),
        )
        np.savez_compressed(
            args.solution_output,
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
        payload.update(solve_stats)
        payload["solution_output"] = str(args.solution_output)
        if exact is not None:
            error = solution - exact
            inner0 = mesh.inner_indices.astype(np.int64) - 1
            ref_inner = max(float(np.sqrt(np.mean(exact[inner0] ** 2))), 1.0e-300)
            payload.update(
                {
                    "error_l2_rms_inner": float(np.sqrt(np.mean(error[inner0] ** 2))),
                    "error_relative_l2_rms_inner": float(np.sqrt(np.mean(error[inner0] ** 2)) / ref_inner),
                    "error_linf_inner": float(np.max(np.abs(error[inner0]))),
                    "error_linf_all": float(np.max(np.abs(error))),
                }
            )
        if args.plot:
            plot_solution(mesh, solution, args.plot_output, exact=exact)
            payload["plot"] = str(args.plot_output)
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
