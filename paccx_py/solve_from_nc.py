#!/usr/bin/env python3
"""Load the paccx system from NetCDF and solve it with symmetric SA-AMG.

The non-symmetry of the raw operator comes from the inner-row left
multiplier ``xi(x,y)`` that paccx applies to ``-div(co grad u)``. Dividing
the inner rows by ``xi`` recovers the symmetric (and SPD) form

    -div(co grad u) + (lambda / xi) u = f / xi.

Inputs (under ``--data-dir``):
    hcsrs.nc            : group /hcsr_lvl001/  -> CSR (i, j, val)
    helmholtz_data.nc   : xi[inner], co, lambda[inner], rhs, sol, guess
    multigrid.nc        : group /mesh_lvl_001/ -> inner/boundary/ghost indices

Steps:
    1. Load CSR + metadata, sanity-check ``A @ sol ≈ rhs``.
    2. Apply xi-symmetrization (only inner rows).
    3. Optionally sign-flip negative-diagonal boundary rows.
    4. Optionally prune identity ghost rows.
    5. Run FGMRES with symmetric smoothed-aggregation AMG and report
       against ``sol``.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pyamg
from scipy import sparse
from scipy.sparse.linalg import LinearOperator

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@dataclass
class System:
    A: sparse.csr_matrix
    b: np.ndarray
    sol: np.ndarray
    guess: np.ndarray
    inner_idx: np.ndarray
    boundary_idx: np.ndarray
    ghost_idx: np.ndarray
    xi: np.ndarray
    co: np.ndarray
    lam: np.ndarray


def _load_csr(path: Path, level: int = 1) -> sparse.csr_matrix:
    ds = nc.Dataset(path, "r")
    try:
        g = ds.groups[f"hcsr_lvl{level:03d}"]
        indptr = np.asarray(g.variables["i"][:], dtype=np.int32)
        indices = np.asarray(g.variables["j"][:], dtype=np.int32)
        data = np.asarray(g.variables["val"][:], dtype=np.float64)
    finally:
        ds.close()
    if indptr[0] == 1:
        indptr = indptr - 1
        indices = indices - 1
    elif indptr[0] != 0:
        raise ValueError(f"Unsupported CSR base index: indptr[0]={indptr[0]}")
    n = indptr.size - 1
    return sparse.csr_matrix((data, indices, indptr), shape=(n, n)).tocsr()


def _load_helmholtz(path: Path) -> dict[str, np.ndarray]:
    ds = nc.Dataset(path, "r")
    try:
        return {
            k: np.asarray(ds.variables[k][:], dtype=np.float64)
            for k in ("xi", "co", "lambda", "rhs", "sol", "guess")
        }
    finally:
        ds.close()


def _load_mesh_indices(path: Path, level: int = 1) -> dict[str, np.ndarray]:
    ds = nc.Dataset(path, "r")
    try:
        g = ds.groups[f"mesh_lvl_{level:03d}"]
        return {
            "inner": np.asarray(g.variables["inner_indices"][:], dtype=np.int64) - 1,
            "boundary": np.asarray(g.variables["boundary_indices"][:], dtype=np.int64) - 1,
            "ghost": np.asarray(g.variables["ghost_indices"][:], dtype=np.int64) - 1,
        }
    finally:
        ds.close()


def load_system(data_dir: Path) -> System:
    A = _load_csr(data_dir / "hcsrs.nc", level=1)
    h = _load_helmholtz(data_dir / "helmholtz_data.nc")
    m = _load_mesh_indices(data_dir / "multigrid.nc", level=1)
    return System(
        A=A,
        b=h["rhs"],
        sol=h["sol"],
        guess=h["guess"],
        inner_idx=m["inner"],
        boundary_idx=m["boundary"],
        ghost_idx=m["ghost"],
        xi=h["xi"],
        co=h["co"],
        lam=h["lambda"],
    )


def xi_symmetrize(
    A: sparse.csr_matrix,
    b: np.ndarray,
    inner_idx: np.ndarray,
    xi: np.ndarray,
    *,
    rel_tol: float = 1.0e-12,
) -> tuple[sparse.csr_matrix, np.ndarray, int]:
    """Left-scale inner rows by ``1/xi`` to symmetrise the inner block.

    Rows where ``|xi| < rel_tol * max|xi|`` cannot be inverted directly;
    on those rows the diffusive term is annihilated and the equation
    reduces to ``lam[i] u[i] ≈ f[i]``. We scale those rows by ``1/diag``
    instead, normalising the diagonal to 1 (the off-diagonals — already
    proportional to ``xi`` — become numerically negligible).
    Returns ``(A_sym, b_sym, n_degenerate_rows)``.
    """
    n = A.shape[0]
    if inner_idx.size != xi.size:
        raise ValueError(
            f"inner_idx size {inner_idx.size} != xi size {xi.size}"
        )
    xi_abs_max = float(np.max(np.abs(xi)))
    if xi_abs_max == 0.0:
        raise ValueError("xi is identically zero.")
    threshold = float(rel_tol) * xi_abs_max
    too_small = np.abs(xi) < threshold

    scale = np.ones(n, dtype=np.float64)
    safe = ~too_small
    scale[inner_idx[safe]] = 1.0 / xi[safe]

    if too_small.any():
        small_rows = inner_idx[too_small]
        small_diag = np.asarray(A.diagonal(), dtype=np.float64)[small_rows]
        if np.any(np.abs(small_diag) <= 1.0e-30):
            raise ValueError(
                "Inner row with xi≈0 also has zero diagonal; cannot resolve."
            )
        scale[small_rows] = 1.0 / small_diag

    A_sym = (sparse.diags(scale) @ A).tocsr()
    b_sym = scale * np.asarray(b, dtype=np.float64)
    return A_sym, b_sym, int(too_small.sum())


def flip_negative_diagonal_rows(
    A: sparse.csr_matrix, b: np.ndarray
) -> tuple[sparse.csr_matrix, np.ndarray, int]:
    diag = np.asarray(A.diagonal(), dtype=np.float64)
    neg = diag < 0.0
    n_flipped = int(neg.sum())
    if n_flipped == 0:
        return A, b, 0
    sign = np.where(neg, -1.0, 1.0)
    A_new = (sparse.diags(sign) @ A).tocsr()
    return A_new, sign * b, n_flipped


def prune_identity_ghost_rows(
    A: sparse.csr_matrix, b: np.ndarray
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Drop rows that are pure identity. Returns (A_red, b_red, keep_mask)."""
    A = A.tocsr()
    nz = np.diff(A.indptr)
    diag = np.asarray(A.diagonal(), dtype=np.float64)
    is_identity = (nz == 1) & np.isclose(diag, 1.0)
    if not is_identity.any():
        return A, b, np.ones(A.shape[0], dtype=bool)
    ghost_idx = np.where(is_identity)[0]
    x_known = b[ghost_idx]
    contrib = A.tocsc()[:, ghost_idx] @ x_known
    b_updated = b - contrib
    keep = ~is_identity
    return A[keep, :][:, keep].tocsr(), b_updated[keep], keep


def report_symmetry(A: sparse.csr_matrix, label: str) -> None:
    asym = abs(A - A.transpose()).max() / max(abs(A).max(), 1e-30)
    diag = np.asarray(A.diagonal(), dtype=np.float64)
    print(
        f"  {label}: ||A-A^T||/||A|| = {asym:.3e}, "
        f"diag in [{diag.min():.3e}, {diag.max():.3e}], "
        f"#neg-diag = {int((diag < 0).sum())}"
    )


def scale_rhs_by_norm(b: np.ndarray) -> tuple[np.ndarray, float]:
    rhs_norm = float(np.linalg.norm(b))
    if rhs_norm <= 0.0:
        return np.asarray(b, dtype=np.float64), 1.0
    return np.asarray(b, dtype=np.float64) / rhs_norm, rhs_norm


def build_amg_preconditioner(A: sparse.csr_matrix) -> tuple[LinearOperator, float]:
    t0 = time.perf_counter()
    ml = pyamg.smoothed_aggregation_solver(A.tocsr())
    return ml.aspreconditioner(cycle="V"), time.perf_counter() - t0


class _StreamingResiduals(list):
    """List subclass that prints each residual as the Krylov solver appends it."""

    def __init__(self, label: str, *, every: int = 1) -> None:
        super().__init__()
        self.label = label
        self.every = max(int(every), 1)
        self._t0 = time.perf_counter()

    def append(self, value):  # type: ignore[override]
        super().append(value)
        v = float(value)
        if not np.isfinite(v):
            return
        i = len(self) - 1
        r0 = float(self[0])
        rel = v / max(r0, 1.0e-30)
        if i == 0 or (i % self.every) == 0:
            elapsed = time.perf_counter() - self._t0
            print(
                f"    [{self.label}] iter={i:4d} res={v:.3e} "
                f"rel={rel:.3e} ({elapsed:6.2f}s)",
                flush=True,
            )


def run_bicgstab(
    label: str,
    A: sparse.csr_matrix,
    b: np.ndarray,
    M: LinearOperator,
    *,
    setup_s: float,
    rtol: float,
    maxiter: int,
    print_every: int = 1,
    solution_scale: float = 1.0,
    b_ref: np.ndarray | None = None,
    sol_ref: np.ndarray | None = None,
) -> None:
    residuals = _StreamingResiduals(label, every=print_every)
    t0 = time.perf_counter()
    x, info = pyamg.krylov.bicgstab(
        A, b, M=M, tol=float(rtol),
        maxiter=int(maxiter),
        residuals=residuals,
    )
    solve_s = time.perf_counter() - t0
    x_phys = float(solution_scale) * np.asarray(x, dtype=np.float64)
    b_phys = b if b_ref is None else np.asarray(b_ref, dtype=np.float64)
    history = [float(r) for r in residuals if np.isfinite(r)]
    iters = max(len(history) - 1, 0)
    rel_drop = history[-1] / max(history[0], 1e-30) if len(history) >= 2 else float("nan")
    rho = rel_drop ** (1.0 / max(iters, 1)) if iters > 0 else float("nan")
    rel_res = float(np.linalg.norm(b_phys - A @ x_phys) / max(np.linalg.norm(b_phys), 1e-30))
    sol_err = (
        float(np.linalg.norm(x_phys - sol_ref) / max(np.linalg.norm(sol_ref), 1e-30))
        if sol_ref is not None else float("nan")
    )
    print(
        f"  {label:32s} setup={setup_s:7.3f}s solve={solve_s:7.3f}s "
        f"iters={iters:4d} info={info:3d} "
        f"relres={rel_res:.2e} rho={rho:.3f} "
        f"||x-sol||/||sol||={sol_err:.2e}"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data-dir", type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    p.add_argument("--rtol", type=float, default=1.0e-8)
    p.add_argument("--maxiter", type=int, default=400)
    p.add_argument(
        "--no-xi", dest="xi_sym", action="store_false",
        help="Skip xi-symmetrization (run on the raw matrix).",
    )
    p.add_argument(
        "--no-flip-neg-diag", dest="flip_neg_diag", action="store_false",
        help="Skip sign-flipping rows with negative diagonal.",
    )
    p.add_argument(
        "--no-prune-ghost", dest="prune_ghost", action="store_false",
        help="Skip pruning identity ghost rows.",
    )
    p.add_argument(
        "--print-every", type=int, default=1,
        help="Print BiCGSTAB residual every N iterations (1 = every iter).",
    )
    p.set_defaults(xi_sym=True, flip_neg_diag=True, prune_ghost=True)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    sys_ = load_system(args.data_dir)
    A, b = sys_.A, sys_.b.copy()
    sol = sys_.sol

    # Sanity-check the loaded data: A @ sol should match rhs.
    sanity = float(np.linalg.norm(A @ sol - b) / max(np.linalg.norm(b), 1e-30))
    print(
        f"Loaded system: n={A.shape[0]}, nnz={A.nnz}, "
        f"||A@sol - b||/||b|| = {sanity:.3e}"
    )
    print(
        f"  inner={sys_.inner_idx.size}, boundary={sys_.boundary_idx.size}, "
        f"ghost={sys_.ghost_idx.size}"
    )

    print("\n=== preprocessing ===")
    report_symmetry(A, "raw                          ")

    if args.xi_sym:
        A, b, n_degen = xi_symmetrize(A, b, sys_.inner_idx, sys_.xi)
        if n_degen:
            print(f"  xi-symmetrize: {n_degen} inner rows had |xi|≈0 (scaled by 1/diag)")
        report_symmetry(A, "after xi-symmetrize          ")

    if args.flip_neg_diag:
        A, b, n_flip = flip_negative_diagonal_rows(A, b)
        print(f"  sign-flipped {n_flip} negative-diagonal rows")
        report_symmetry(A, "after sign-flip              ")

    sol_red = sol
    if args.prune_ghost:
        n_before = A.shape[0]
        A, b, keep_mask = prune_identity_ghost_rows(A, b)
        print(f"  pruned {n_before - A.shape[0]} identity ghost rows")
        report_symmetry(A, "after prune                  ")
        sol_red = sol[keep_mask]

    # Verify reduced system is still consistent.
    sanity_red = float(np.linalg.norm(A @ sol_red - b) / max(np.linalg.norm(b), 1e-30))
    print(f"  ||A_red @ sol_red - b_red||/||b_red|| = {sanity_red:.3e}")

    b_unscaled = b.copy()
    b, rhs_norm = scale_rhs_by_norm(b)
    print(f"  rhs scaling factor  : 1 / {rhs_norm:.3e}")

    print("\n=== solve (BiCGSTAB + SA-AMG) ===")

    M_amg, amg_setup = build_amg_preconditioner(A)
    run_bicgstab(
        "AMG-SA (symmetric)",
        A, b, M_amg, setup_s=amg_setup,
        rtol=args.rtol, maxiter=args.maxiter,
        print_every=args.print_every,
        solution_scale=rhs_norm,
        b_ref=b_unscaled,
        sol_ref=sol_red,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
