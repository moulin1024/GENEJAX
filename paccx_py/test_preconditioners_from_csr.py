#!/usr/bin/env python3
"""Compare polynomial and PyAMG preconditioners from a saved CSR system."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import sparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "LARS"))

from paccx_py.test_rational_preconditioner import (
    _print_result,
    build_polynomial_preconditioner,
    run_fgmres,
)
from schrodinger.linear import (
    build_amg_hierarchy,
    left_scale_system_by_diagonal,
)


def load_csr_system(matrix_dir: Path) -> tuple[sparse.csr_matrix, np.ndarray]:
    row_ptr = np.fromfile(matrix_dir / "row_ptr.bin", dtype=np.int32)
    col_ind = np.fromfile(matrix_dir / "col_ind.bin", dtype=np.int32)
    val = np.fromfile(matrix_dir / "val.bin", dtype=np.float64)
    rhs = np.fromfile(matrix_dir / "rhs.bin", dtype=np.float64)

    if row_ptr.size != rhs.size + 1:
        raise ValueError(
            f"CSR row_ptr size {row_ptr.size} is inconsistent with rhs size {rhs.size}"
        )

    n = rhs.size
    if row_ptr[0] == 1:
        row_ptr = row_ptr - 1
        col_ind = col_ind - 1
    elif row_ptr[0] != 0:
        raise ValueError(f"Unsupported CSR index base: row_ptr[0]={row_ptr[0]}")

    A = sparse.csr_matrix((val, col_ind, row_ptr), shape=(n, n))
    return A.tocsr(), rhs


def flip_negative_diagonal_rows(
    A: sparse.csr_matrix, b: np.ndarray
) -> tuple[sparse.csr_matrix, np.ndarray, int]:
    """Multiply rows with negative diagonal by -1 so the diagonal is non-negative.

    Used to clean up paccx-style boundary rows whose discrete-normal stencil
    produces a large negative on the diagonal — these rows make D^{-1}A
    indefinite even when the inner block is well-behaved.
    """
    diag = np.asarray(A.diagonal(), dtype=np.float64)
    neg_mask = diag < 0.0
    n_flipped = int(neg_mask.sum())
    if n_flipped == 0:
        return A, b, 0
    sign = np.where(neg_mask, -1.0, 1.0)
    A_new = (sparse.diags(sign) @ A).tocsr()
    b_new = sign * np.asarray(b, dtype=np.float64)
    return A_new, b_new, n_flipped


def prune_identity_ghost_rows(
    A: sparse.csr_matrix, b: np.ndarray
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Drop rows that are pure identity (single nonzero on the diagonal == 1).

    Solution components on those rows are known directly: ``x_ghost = b_ghost``.
    Their contribution is folded back into the RHS of the surviving rows.
    """
    A = A.tocsr()
    nz_per_row = np.diff(A.indptr)
    diag = np.asarray(A.diagonal(), dtype=np.float64)
    is_identity = (nz_per_row == 1) & np.isclose(diag, 1.0)
    if not is_identity.any():
        return A, np.asarray(b, dtype=np.float64)

    ghost_idx = np.where(is_identity)[0]
    x_known = np.asarray(b, dtype=np.float64)[ghost_idx]
    contrib = A.tocsc()[:, ghost_idx] @ x_known
    b_updated = np.asarray(b, dtype=np.float64) - contrib

    keep_mask = ~is_identity
    A_red = A[keep_mask, :][:, keep_mask].tocsr()
    return A_red, b_updated[keep_mask]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--matrix-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    parser.add_argument("--rtol", type=float, default=1.0e-8)
    parser.add_argument("--restart", type=int, default=100)
    parser.add_argument("--maxiter", type=int, default=400)
    parser.add_argument("--poly-prec-degree", type=int, default=24)
    parser.add_argument("--poly-lambda-floor", type=float, default=1.25e-1)
    parser.add_argument(
        "--poly-upper-bound-method",
        choices=("power", "lanczos", "gershgorin", "eigsh"),
        default="lanczos",
    )
    parser.add_argument("--poly-power-iters", type=int, default=12)
    parser.add_argument("--poly-lanczos-steps", type=int, default=12)
    parser.add_argument(
        "--no-prune-ghost",
        dest="prune_ghost",
        action="store_false",
        help="Skip eliminating identity ghost rows.",
    )
    parser.add_argument(
        "--no-flip-neg-diag",
        dest="flip_neg_diag",
        action="store_false",
        help="Skip flipping rows with negative diagonal.",
    )
    parser.set_defaults(prune_ghost=True, flip_neg_diag=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    A, b = load_csr_system(args.matrix_dir)
    n0, nnz0 = A.shape[0], A.nnz
    print(
        f"Loaded CSR system from {args.matrix_dir}: "
        f"n={n0}, nnz={nnz0}, rel_rhs_norm={np.linalg.norm(b):.3e}"
    )

    if args.flip_neg_diag:
        A, b, n_flipped = flip_negative_diagonal_rows(A, b)
        print(f"Sign-flipped {n_flipped} rows with negative diagonal.")
    if args.prune_ghost:
        A, b = prune_identity_ghost_rows(A, b)
        print(
            f"Pruned {n0 - A.shape[0]} identity ghost rows: "
            f"n={A.shape[0]}, nnz={A.nnz}"
        )

    poly = build_polynomial_preconditioner(
        A,
        degree=args.poly_prec_degree,
        lambda_floor=args.poly_lambda_floor,
        upper_bound_method=args.poly_upper_bound_method,
        power_iters=args.poly_power_iters,
        lanczos_steps=args.poly_lanczos_steps,
    )
    print(
        f"Polynomial preconditioner: degree={poly.degree}, "
        f"method={poly.bound_method}, "
        f"interval=[{poly.interval_min:.3e}, {poly.interval_max:.3e}]"
    )
    _print_result(
        run_fgmres(
            "FGMRES + poly(cheb)",
            A,
            b,
            poly.operator,
            setup_time_s=poly.setup_time_s,
            rtol=args.rtol,
            maxiter=args.maxiter,
            restart=args.restart,
        )
    )

    A_scaled, b_scaled, _ = left_scale_system_by_diagonal(A, b)
    ml, amg_stats = build_amg_hierarchy(A)
    amg_prec = ml.aspreconditioner(cycle=getattr(ml, "_codex_cycle", "V"))
    amg_result = run_fgmres(
        "FGMRES + PyAMG",
        A_scaled,
        b_scaled,
        amg_prec,
        setup_time_s=amg_stats.setup_time_s,
        rtol=args.rtol,
        maxiter=args.maxiter,
        restart=args.restart,
        residual_A=A,
        residual_b=b,
    )
    _print_result(amg_result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
