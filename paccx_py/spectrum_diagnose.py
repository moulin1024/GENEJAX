#!/usr/bin/env python3
"""Exact spectral diagnostics for the paccx CSR system.

Loads the CSR system from ``data/`` (same format as
``test_preconditioners_from_csr.py``), optionally cleans up the ghost
identity rows and the negative-diagonal boundary rows, then characterises
the spectrum of the diagonally-scaled operator ``D^{-1} A`` in three
layers of increasing cost:

  1. Cheap structural stats (diagonal, sparsity pattern, symmetry).
  2. Field-of-values bounds via the Hermitian and skew-Hermitian parts:
        H = (A_s + A_s^T) / 2,   S = (A_s - A_s^T) / 2
     For any complex eigenvalue ``lam`` of A_s we have
        Re(lam) in [lam_min(H), lam_max(H)]
        |Im(lam)| <= sigma_max(S)
     This is exact (not a probabilistic estimate) and uses ARPACK on
     the symmetric / skew-symmetric parts.
  3. Optional Arnoldi sample of the actual non-symmetric spectrum
     (``--arnoldi-k``); with ``--shift-invert`` it picks up the
     near-zero eigenvalues that drive Krylov stagnation.

The script then prints a verdict on whether a real-interval Chebyshev
polynomial preconditioner is viable for this operator, and what the
tightest fit interval would look like.

Usage:
  python -m paccx_py.spectrum_diagnose
  python -m paccx_py.spectrum_diagnose --arnoldi-k 40 --shift-invert
  python -m paccx_py.spectrum_diagnose --save-spectrum spectrum.npz
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, eigs, eigsh, svds

def load_csr_system(matrix_dir: Path) -> tuple[sparse.csr_matrix, np.ndarray]:
    row_ptr = np.fromfile(matrix_dir / "row_ptr.bin", dtype=np.int32)
    col_ind = np.fromfile(matrix_dir / "col_ind.bin", dtype=np.int32)
    val = np.fromfile(matrix_dir / "val.bin", dtype=np.float64)
    rhs = np.fromfile(matrix_dir / "rhs.bin", dtype=np.float64)
    if row_ptr.size != rhs.size + 1:
        raise ValueError(
            f"row_ptr size {row_ptr.size} != rhs size {rhs.size} + 1"
        )
    n = rhs.size
    if row_ptr[0] == 1:
        row_ptr = row_ptr - 1
        col_ind = col_ind - 1
    elif row_ptr[0] != 0:
        raise ValueError(f"unsupported CSR base index: row_ptr[0]={row_ptr[0]}")
    A = sparse.csr_matrix((val, col_ind, row_ptr), shape=(n, n))
    return A.tocsr(), rhs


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
    return A_new, sign * np.asarray(b, dtype=np.float64), n_flipped


def prune_identity_ghost_rows(
    A: sparse.csr_matrix, b: np.ndarray
) -> tuple[sparse.csr_matrix, np.ndarray]:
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
    keep = ~is_identity
    return A[keep, :][:, keep].tocsr(), b_updated[keep]


@dataclass
class SymExtremes:
    lam_min: float
    lam_max: float
    skew_norm: float


def _structural_report(A: sparse.csr_matrix, b: np.ndarray) -> None:
    n = A.shape[0]
    diag = np.asarray(A.diagonal(), dtype=np.float64)
    nz = np.diff(A.indptr)
    print(f"n={n}, nnz={A.nnz}, ||b||_2={np.linalg.norm(b):.3e}")
    print(
        f"  diag: min={diag.min():.3e}, max={diag.max():.3e}, "
        f"#neg={int((diag < 0).sum())}, #zero={int((diag == 0).sum())}"
    )
    pattern = {k: int((nz == k).sum()) for k in (0, 1, 2, 3, 4, 5)}
    pattern[">5"] = int((nz > 5).sum())
    print(f"  row-nnz histogram: {pattern}")

    asym = abs(A - A.transpose()).max() / max(abs(A).max(), 1e-30)
    print(f"  ||A - A^T||_inf / ||A||_inf = {asym:.3e}")

    # Row diagonal dominance: |diag_i| - sum_{j != i} |A_ij|
    abs_row_sum = np.asarray(np.abs(A).sum(axis=1)).ravel()
    off_diag_sum = abs_row_sum - np.abs(diag)
    safe_diag = np.where(np.abs(diag) > 0, np.abs(diag), 1.0)
    ratio = off_diag_sum / safe_diag
    n_strict = int((off_diag_sum < np.abs(diag)).sum())
    print(
        f"  diag-dominance: rows with |diag| > sum|off-diag|: {n_strict}/{n} "
        f"({100.0 * n_strict / n:.1f}%)"
    )
    print(
        f"  row off-diag/|diag| ratio: median={np.median(ratio):.3e}, "
        f"max={ratio.max():.3e}, p99={np.percentile(ratio, 99):.3e}"
    )


def _scaled_operator(A: sparse.csr_matrix) -> sparse.csr_matrix:
    diag = np.asarray(A.diagonal(), dtype=np.float64)
    if np.any(diag == 0.0):
        raise RuntimeError("Cannot Jacobi-scale: zero on the diagonal.")
    return (sparse.diags(1.0 / diag) @ A).tocsr()


def _hermitian_extremes(A_s: sparse.csr_matrix, *, tol: float) -> SymExtremes:
    """Exact (ARPACK) extremes of H = (A_s + A_s^T)/2 and ||S|| = ||A_s-A_s^T||/2."""
    H = ((A_s + A_s.transpose()) * 0.5).tocsr()
    S = ((A_s - A_s.transpose()) * 0.5).tocsr()

    t0 = time.perf_counter()
    lam_max = float(eigsh(H, k=1, which="LA", return_eigenvectors=False, tol=tol)[0])
    lam_min = float(eigsh(H, k=1, which="SA", return_eigenvectors=False, tol=tol)[0])
    print(f"  H = sym(D^-1 A) extremes: {time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    if S.nnz == 0:
        skew_norm = 0.0
    else:
        skew_norm = float(svds(S, k=1, which="LM", return_singular_vectors=False)[0])
    print(f"  ||S = skew(D^-1 A)||_2: {time.perf_counter() - t0:.2f}s")

    return SymExtremes(lam_min=lam_min, lam_max=lam_max, skew_norm=skew_norm)


def _arnoldi_sample(
    A_s: sparse.csr_matrix,
    *,
    k: int,
    shift_invert: bool,
    tol: float,
) -> np.ndarray:
    """Arnoldi-based sample of the non-symmetric spectrum of A_s."""
    print(f"  Arnoldi sample: k={k}, shift_invert={shift_invert}")
    samples: list[np.ndarray] = []

    t0 = time.perf_counter()
    vals_lm = eigs(A_s, k=k, which="LM", return_eigenvectors=False, tol=tol)
    samples.append(vals_lm)
    print(f"    which=LM: {time.perf_counter() - t0:.2f}s, "
          f"|lam| in [{np.abs(vals_lm).min():.3e}, {np.abs(vals_lm).max():.3e}]")

    t0 = time.perf_counter()
    try:
        vals_sr = eigs(A_s, k=k, which="SR", return_eigenvectors=False, tol=tol,
                       maxiter=10000)
        samples.append(vals_sr)
        print(f"    which=SR: {time.perf_counter() - t0:.2f}s, "
              f"Re(lam) min={vals_sr.real.min():.3e}")
    except Exception as exc:  # noqa: BLE001
        print(f"    which=SR failed: {exc}")

    if shift_invert:
        t0 = time.perf_counter()
        try:
            vals_si = eigs(A_s, k=k, sigma=0.0, which="LM",
                           return_eigenvectors=False, tol=tol, maxiter=10000)
            samples.append(vals_si)
            print(f"    sigma=0 (near-zero): {time.perf_counter() - t0:.2f}s, "
                  f"|lam| min={np.abs(vals_si).min():.3e}")
        except Exception as exc:  # noqa: BLE001
            print(f"    sigma=0 failed: {exc} "
                  f"(install scipy.sparse.linalg requires LU; large n is slow)")

    return np.concatenate(samples) if samples else np.zeros(0, dtype=complex)


def _polynomial_verdict(extremes: SymExtremes) -> None:
    print("\n=== Chebyshev polynomial preconditioner verdict ===")
    if extremes.lam_min <= 0.0:
        print(
            f"  REAL-INTERVAL FIT IS UNSAFE: sym part has lam_min={extremes.lam_min:.3e} <= 0.\n"
            "  The spectrum of D^-1 A straddles or crosses zero, so 1/x is\n"
            "  singular inside any interval covering it. Real-Chebyshev\n"
            "  polynomial preconditioning will diverge on the indefinite\n"
            "  modes. Use AMG, ILU, or a complex-shifted rational/poly\n"
            "  preconditioner instead."
        )
        return

    a = extremes.lam_min
    b = extremes.lam_max
    print(f"  Sym-part interval [a, b] = [{a:.3e}, {b:.3e}], kappa(H) = {b/a:.3e}")
    print(
        f"  Skew norm ||S||_2 = {extremes.skew_norm:.3e}\n"
        f"    field-of-values box: Re in [{a:.3e}, {b:.3e}], |Im| <= {extremes.skew_norm:.3e}\n"
        f"    aspect ratio |Im|/Re_range = {extremes.skew_norm / max(b - a, 1e-30):.3e}"
    )
    if extremes.skew_norm > 0.5 * (b - a):
        print(
            "  WARNING: |Im| range is comparable to Re range. The spectrum of\n"
            "  the non-symmetric A_s is NOT inside the real interval — Chebyshev\n"
            "  fit on [a, b] is a poor proxy. Consider GMRES-polynomial\n"
            "  (residual-min basis on Arnoldi sample) or AMG."
        )
    else:
        # estimate optimal contraction factor
        kappa = b / a
        rho = (np.sqrt(kappa) - 1.0) / (np.sqrt(kappa) + 1.0)
        print(
            f"  Estimated per-application contraction at degree d: rho^d with rho={rho:.3f}\n"
            f"  Suggested CLI: --poly-lambda-floor {a:.3e} (do NOT use a hard-coded floor)"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--matrix-dir", type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    p.add_argument(
        "--no-prune-ghost", dest="prune_ghost", action="store_false",
        help="Skip eliminating identity ghost rows.",
    )
    p.add_argument(
        "--no-flip-neg-diag", dest="flip_neg_diag", action="store_false",
        help="Skip sign-flipping rows with negative diagonal.",
    )
    p.set_defaults(prune_ghost=True, flip_neg_diag=True)
    p.add_argument(
        "--arpack-tol", type=float, default=1e-4,
        help="Convergence tolerance for ARPACK (default 1e-4 — relax for speed).",
    )
    p.add_argument(
        "--arnoldi-k", type=int, default=0,
        help="If >0, run Arnoldi sample with that many Ritz pairs.",
    )
    p.add_argument(
        "--shift-invert", action="store_true",
        help="Use sigma=0 shift-invert in Arnoldi (LU on D^-1 A — slow).",
    )
    p.add_argument(
        "--save-spectrum", type=Path, default=None,
        help="If set, dump the Arnoldi sample to an .npz file.",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    A, b = load_csr_system(args.matrix_dir)

    print("=== raw system ===")
    _structural_report(A, b)

    if args.flip_neg_diag:
        A, b, n_flipped = flip_negative_diagonal_rows(A, b)
        print(f"\nSign-flipped {n_flipped} rows with negative diagonal.")
    if args.prune_ghost:
        n_before = A.shape[0]
        A, b = prune_identity_ghost_rows(A, b)
        print(f"Pruned {n_before - A.shape[0]} identity ghost rows.")

    print("\n=== cleaned system ===")
    _structural_report(A, b)

    print("\n=== diagonally-scaled system (A_s = D^-1 A, b_s = D^-1 b) ===")
    A_s = _scaled_operator(A)
    diag_inv = 1.0 / np.asarray(A.diagonal(), dtype=np.float64)
    b_s = diag_inv * b
    _structural_report(A_s, b_s)

    print("\n=== Field-of-values of D^-1 A (exact ARPACK) ===")
    extremes = _hermitian_extremes(A_s, tol=args.arpack_tol)
    print(
        f"  lam_min(H)={extremes.lam_min:.6e}  "
        f"lam_max(H)={extremes.lam_max:.6e}  "
        f"||S||_2={extremes.skew_norm:.6e}"
    )

    spectrum_sample = np.zeros(0, dtype=complex)
    if args.arnoldi_k > 0:
        print(f"\n=== Arnoldi sample of D^-1 A ===")
        spectrum_sample = _arnoldi_sample(
            A_s, k=int(args.arnoldi_k),
            shift_invert=args.shift_invert,
            tol=args.arpack_tol,
        )
        if spectrum_sample.size:
            re = spectrum_sample.real
            im = spectrum_sample.imag
            print(
                f"  Re(lam): min={re.min():.3e}, max={re.max():.3e}\n"
                f"  Im(lam): min={im.min():.3e}, max={im.max():.3e}\n"
                f"  |lam|:   min={np.abs(spectrum_sample).min():.3e}, "
                f"max={np.abs(spectrum_sample).max():.3e}"
            )

    _polynomial_verdict(extremes)

    if args.save_spectrum is not None and spectrum_sample.size:
        np.savez(
            args.save_spectrum,
            spectrum=spectrum_sample,
            lam_min_H=extremes.lam_min,
            lam_max_H=extremes.lam_max,
            skew_norm=extremes.skew_norm,
        )
        print(f"\nSaved spectrum sample -> {args.save_spectrum}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
