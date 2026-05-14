#!/usr/bin/env python3
"""Solve the transformed Ampere Schrödinger problem with FGMRES + PyAMG.

This compares directly against the cached AAA online path on the step-1
transformed system

    H psi = s

stored under ``data/ampere_like_schrodinger_step1``.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyamg
from scipy import sparse


@dataclass(frozen=True)
class SolveMetrics:
    solve_time_s: float
    info: int
    iterations: int
    relative_residual: float
    relative_error: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "ampere_like_schrodinger_step1",
        help="Directory containing H_schrodinger.npz and transform_data.npz.",
    )
    parser.add_argument(
        "--solver",
        choices=("rs", "sa", "all"),
        default="all",
        help="PyAMG hierarchy to test: Ruge-Stuben, Smoothed Aggregation, or both.",
    )
    parser.add_argument(
        "--scaled",
        action="store_true",
        help="Left-scale by the diagonal before building the AMG hierarchy.",
    )
    parser.add_argument("--rtol", type=float, default=1.0e-8)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--restart", type=int, default=40)
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of repeated solves to time after one hierarchy setup.",
    )
    return parser.parse_args()


def load_problem(data_dir: Path) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    H = sparse.load_npz(data_dir / "H_schrodinger.npz").tocsr()
    data = np.load(data_dir / "transform_data.npz")
    rhs = np.asarray(data["schrodinger_rhs"], dtype=np.float64)
    psi_ref = np.asarray(data["psi_ref"], dtype=np.float64)
    return H, rhs, psi_ref


def maybe_left_scale(
    A: sparse.csr_matrix,
    b: np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    diag = np.asarray(A.diagonal(), dtype=np.float64)
    if np.any(np.abs(diag) <= 1.0e-30):
        raise ValueError("Cannot left-scale: zero diagonal encountered.")
    inv_diag = 1.0 / diag
    A_scaled = (sparse.diags(inv_diag) @ A).tocsr()
    b_scaled = inv_diag * b
    return A_scaled, b_scaled


def build_solver(kind: str, A: sparse.csr_matrix):
    if kind == "rs":
        return pyamg.ruge_stuben_solver(A)
    if kind == "sa":
        return pyamg.smoothed_aggregation_solver(A)
    raise ValueError(f"Unsupported solver kind {kind!r}")


def solve_once(
    A: sparse.csr_matrix,
    rhs: np.ndarray,
    psi_ref: np.ndarray,
    ml,
    *,
    rtol: float,
    maxiter: int,
    restart: int,
) -> SolveMetrics:
    residuals: list[float] = []
    t0 = time.perf_counter()
    psi, info = pyamg.krylov.fgmres(
        A,
        rhs,
        M=ml.aspreconditioner(cycle="V"),
        tol=float(rtol),
        maxiter=int(maxiter),
        restart=int(restart),
        residuals=residuals,
    )
    solve_time = time.perf_counter() - t0
    rel_res = float(np.linalg.norm(rhs - A @ psi) / max(np.linalg.norm(rhs), 1.0e-30))
    rel_err = float(np.linalg.norm(psi - psi_ref) / max(np.linalg.norm(psi_ref), 1.0e-30))
    return SolveMetrics(
        solve_time_s=solve_time,
        info=int(info),
        iterations=max(len(residuals) - 1, 0),
        relative_residual=rel_res,
        relative_error=rel_err,
    )


def report(kind: str, scaled: bool, setup_time_s: float, metrics: list[SolveMetrics], ml) -> None:
    first = metrics[0]
    solve_times = np.asarray([m.solve_time_s for m in metrics], dtype=np.float64)
    print(
        f"{kind:>2s} scaled={str(scaled):5s} "
        f"setup={setup_time_s:7.3f}s "
        f"solve_first={first.solve_time_s:7.3f}s "
        f"solve_mean={solve_times.mean():7.3f}s "
        f"solve_min={solve_times.min():7.3f}s "
        f"iters={first.iterations:3d} info={first.info:2d} "
        f"relres={first.relative_residual:.3e} "
        f"relerr={first.relative_error:.3e} "
        f"levels={len(ml.levels):2d} "
        f"opcx={ml.operator_complexity():.3f} "
        f"gridcx={ml.grid_complexity():.3f}"
    )


def main() -> int:
    args = parse_args()
    H, rhs, psi_ref = load_problem(args.data_dir)
    A = H
    b = rhs
    if args.scaled:
        A, b = maybe_left_scale(H, rhs)

    kinds = ("rs", "sa") if args.solver == "all" else (args.solver,)
    print(
        f"Loaded transformed system: n={A.shape[0]}, nnz={A.nnz}, "
        f"scaled={args.scaled}, repeats={args.repeats}"
    )
    print(
        f"  diag in [{A.diagonal().min():.3e}, {A.diagonal().max():.3e}], "
        f"sym defect={abs(A - A.transpose()).max() / max(abs(A).max(), 1.0e-30):.3e}"
    )

    for kind in kinds:
        t0 = time.perf_counter()
        ml = build_solver(kind, A)
        setup_time_s = time.perf_counter() - t0
        metrics = [
            solve_once(
                A,
                b,
                psi_ref,
                ml,
                rtol=args.rtol,
                maxiter=args.maxiter,
                restart=args.restart,
            )
            for _ in range(max(args.repeats, 1))
        ]
        report(kind, args.scaled, setup_time_s, metrics, ml)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
