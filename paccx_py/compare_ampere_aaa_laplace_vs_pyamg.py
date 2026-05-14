#!/usr/bin/env python3
"""Compare cached AAA-Laplace and PyAMG preconditioners on H psi = s."""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyamg
from scipy import sparse
from scipy.sparse.linalg import LinearOperator


@dataclass(frozen=True)
class KrylovMetrics:
    label: str
    setup_time_s: float
    solve_time_s: float
    info: int
    iterations: int
    relative_residual: float
    relative_error: float
    extra: dict[str, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transform-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "ampere_like_schrodinger_step1",
        help="Directory containing H_schrodinger.npz, transform_data.npz, and Phi_active.npy.",
    )
    parser.add_argument(
        "--phi-cache",
        type=Path,
        default=None,
        help="Override path to Phi_active.npy.",
    )
    parser.add_argument(
        "--laplace-cache",
        type=Path,
        default=None,
        help="Override path for the cached AAA Laplace coarse matrix.",
    )
    parser.add_argument(
        "--force-rebuild-laplace-cache",
        action="store_true",
        help="Rebuild the cached Laplace coarse matrix even if it already exists.",
    )
    parser.add_argument(
        "--row-block-size",
        type=int,
        default=16384,
        help="Block size for streamed Laplace coarse assembly.",
    )
    parser.add_argument(
        "--pyamg",
        choices=("rs", "sa"),
        default="rs",
        help="PyAMG hierarchy to use for the baseline comparison.",
    )
    parser.add_argument("--rtol", type=float, default=1.0e-8)
    parser.add_argument("--maxiter", type=int, default=100)
    parser.add_argument("--restart", type=int, default=40)
    parser.add_argument(
        "--coarse-rank-rtol",
        type=float,
        default=1.0e-12,
        help="Relative eigenvalue cutoff when pseudo-inverting the AAA Laplace coarse operator.",
    )
    return parser.parse_args()


def load_problem(transform_dir: Path) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    H = sparse.load_npz(transform_dir / "H_schrodinger.npz").tocsr()
    data = np.load(transform_dir / "transform_data.npz")
    rhs = np.asarray(data["schrodinger_rhs"], dtype=np.float64)
    psi_ref = np.asarray(data["psi_ref"], dtype=np.float64)
    cart_i = np.asarray(data["cart_i_active"], dtype=np.int32)
    cart_j = np.asarray(data["cart_j_active"], dtype=np.int32)
    spacing = float(np.asarray(data["spacing"]))
    return H, rhs, psi_ref, cart_i, cart_j, spacing


def build_active_laplacian(
    cart_i: np.ndarray,
    cart_j: np.ndarray,
    spacing: float,
) -> sparse.csr_matrix:
    n = cart_i.size
    if n != cart_j.size:
        raise ValueError("cart_i and cart_j sizes differ.")
    ni = int(cart_i.max()) + 2
    nj = int(cart_j.max()) + 2
    lookup = -np.ones((ni, nj), dtype=np.int64)
    lookup[cart_i, cart_j] = np.arange(n, dtype=np.int64)

    h2_inv = 1.0 / float(spacing * spacing)
    rows = [np.arange(n, dtype=np.int64)]
    cols = [np.arange(n, dtype=np.int64)]
    data = [np.full(n, 4.0 * h2_inv, dtype=np.float64)]

    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ii = cart_i + di
        jj = cart_j + dj
        mask = (ii >= 0) & (ii < ni) & (jj >= 0) & (jj < nj)
        neigh = np.full(n, -1, dtype=np.int64)
        neigh[mask] = lookup[ii[mask], jj[mask]]
        keep = neigh >= 0
        rows.append(np.arange(n, dtype=np.int64)[keep])
        cols.append(neigh[keep])
        data.append(np.full(int(keep.sum()), -h2_inv, dtype=np.float64))

    return sparse.csr_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n, n),
    ).tocsr()


def assemble_coarse_from_phi_cache(
    A: sparse.csr_matrix,
    Phi,
    *,
    row_block_size: int,
) -> np.ndarray:
    n, k = Phi.shape
    if A.shape != (n, n):
        raise ValueError("Operator and Phi cache are inconsistent.")
    G = np.zeros((k, k), dtype=np.complex128)
    for row0 in range(0, n, row_block_size):
        row1 = min(row0 + row_block_size, n)
        cols_needed = np.unique(A.indices[A.indptr[row0]:A.indptr[row1]])
        Phi_rows = np.asarray(Phi[row0:row1], dtype=np.complex128)
        if cols_needed.size == (row1 - row0) and np.array_equal(
            cols_needed, np.arange(row0, row1, dtype=cols_needed.dtype)
        ):
            Phi_cols = Phi_rows
        else:
            Phi_cols = np.asarray(Phi[cols_needed], dtype=np.complex128)
        Y = A[row0:row1, :][:, cols_needed] @ Phi_cols
        G += Phi_rows.conj().T @ Y
    return 0.5 * (G + G.conj().T)


def ensure_laplace_cache(
    laplace_cache: Path,
    *,
    force_rebuild: bool,
    cart_i: np.ndarray,
    cart_j: np.ndarray,
    spacing: float,
    Phi,
    row_block_size: int,
) -> tuple[np.ndarray, dict[str, float]]:
    if laplace_cache.exists() and not force_rebuild:
        data = np.load(laplace_cache)
        meta = {
            "build_time_s": float(data["build_time_s"]),
            "k_basis": float(data["k_basis"]),
            "row_block_size": float(data["row_block_size"]),
            "laplace_nnz": float(data["laplace_nnz"]),
        }
        return np.asarray(data["G_laplace"], dtype=np.complex128), meta

    t0 = time.perf_counter()
    L0 = build_active_laplacian(cart_i, cart_j, spacing)
    G = assemble_coarse_from_phi_cache(L0, Phi, row_block_size=row_block_size)
    build_time_s = time.perf_counter() - t0
    laplace_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        laplace_cache,
        G_laplace=G,
        build_time_s=np.float64(build_time_s),
        k_basis=np.int64(G.shape[0]),
        row_block_size=np.int64(row_block_size),
        laplace_nnz=np.int64(L0.nnz),
        spacing=np.float64(spacing),
    )
    meta = {
        "build_time_s": float(build_time_s),
        "k_basis": float(G.shape[0]),
        "row_block_size": float(row_block_size),
        "laplace_nnz": float(L0.nnz),
    }
    return G, meta


def build_pseudoinverse(G: np.ndarray, rtol: float) -> tuple[np.ndarray, dict[str, float]]:
    w, V = np.linalg.eigh(G)
    w_abs = np.abs(w)
    cutoff = float(rtol) * max(float(w_abs.max()), 1.0e-30)
    keep = w_abs > cutoff
    if not np.any(keep):
        raise RuntimeError("All coarse eigenvalues were filtered out.")
    Ginv = (V[:, keep] / w[keep]) @ V[:, keep].conj().T
    stats = {
        "coarse_eval_max": float(w.max()),
        "coarse_eval_min": float(w.min()),
        "coarse_cutoff": float(cutoff),
        "coarse_rank": float(int(keep.sum())),
    }
    return Ginv, stats


def build_cached_aaa_laplace_inverse(
    Phi,
    Ginv: np.ndarray,
) -> tuple[LinearOperator, dict[str, float]]:
    n = Phi.shape[0]
    stats = {
        "apply_calls": 0.0,
        "project_time_s": 0.0,
        "coarse_time_s": 0.0,
        "reconstruct_time_s": 0.0,
    }

    def apply(vec: np.ndarray) -> np.ndarray:
        r = np.asarray(vec, dtype=np.float64)
        t0 = time.perf_counter()
        coarse_rhs = Phi.conj().T @ r
        stats["project_time_s"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        coeff = Ginv @ coarse_rhs
        stats["coarse_time_s"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        corr = Phi @ coeff
        stats["reconstruct_time_s"] += time.perf_counter() - t0

        stats["apply_calls"] += 1.0
        return np.asarray(corr.real, dtype=np.float64)

    return LinearOperator((n, n), matvec=apply, dtype=np.float64), stats


def run_fgmres(
    label: str,
    A: sparse.csr_matrix,
    rhs: np.ndarray,
    psi_ref: np.ndarray,
    M,
    *,
    setup_time_s: float,
    rtol: float,
    maxiter: int,
    restart: int,
    extra: dict[str, float] | None = None,
) -> KrylovMetrics:
    residuals: list[float] = []
    t0 = time.perf_counter()
    psi, info = pyamg.krylov.fgmres(
        A,
        rhs,
        M=M,
        tol=float(rtol),
        maxiter=int(maxiter),
        restart=int(restart),
        residuals=residuals,
    )
    solve_time_s = time.perf_counter() - t0
    rel_res = float(np.linalg.norm(rhs - A @ psi) / max(np.linalg.norm(rhs), 1.0e-30))
    rel_err = float(np.linalg.norm(psi - psi_ref) / max(np.linalg.norm(psi_ref), 1.0e-30))
    return KrylovMetrics(
        label=label,
        setup_time_s=float(setup_time_s),
        solve_time_s=float(solve_time_s),
        info=int(info),
        iterations=max(len(residuals) - 1, 0),
        relative_residual=rel_res,
        relative_error=rel_err,
        extra={} if extra is None else dict(extra),
    )


def print_metrics(metrics: KrylovMetrics) -> None:
    extra_bits = " ".join(f"{k}={v:.3f}" for k, v in metrics.extra.items())
    print(
        f"{metrics.label:18s} "
        f"setup={metrics.setup_time_s:7.3f}s "
        f"solve={metrics.solve_time_s:7.3f}s "
        f"iters={metrics.iterations:3d} info={metrics.info:2d} "
        f"relres={metrics.relative_residual:.3e} "
        f"relerr={metrics.relative_error:.3e}"
        + (f" {extra_bits}" if extra_bits else "")
    )


def main() -> int:
    args = parse_args()
    transform_dir = args.transform_dir.resolve()
    phi_cache_path = (
        args.phi_cache.resolve()
        if args.phi_cache is not None
        else transform_dir / "Phi_active.npy"
    )
    laplace_cache_path = (
        args.laplace_cache.resolve()
        if args.laplace_cache is not None
        else transform_dir / "aaa_laplace_coarse_matrix.npz"
    )

    if not phi_cache_path.exists():
        raise FileNotFoundError(f"Missing Phi cache: {phi_cache_path}")

    H, rhs, psi_ref, cart_i, cart_j, spacing = load_problem(transform_dir)
    Phi = np.load(phi_cache_path, mmap_mode="r")

    print(
        f"Loaded transformed system: n={H.shape[0]}, nnz={H.nnz}, "
        f"Phi shape={Phi.shape}, spacing={spacing:.6e}"
    )

    laplace_cache_existed = laplace_cache_path.exists() and not args.force_rebuild_laplace_cache
    G_laplace, cache_meta = ensure_laplace_cache(
        laplace_cache_path,
        force_rebuild=args.force_rebuild_laplace_cache,
        cart_i=cart_i,
        cart_j=cart_j,
        spacing=spacing,
        Phi=Phi,
        row_block_size=int(args.row_block_size),
    )
    t0 = time.perf_counter()
    Ginv, coarse_stats = build_pseudoinverse(G_laplace, rtol=args.coarse_rank_rtol)
    coarse_inverse_setup_s = time.perf_counter() - t0
    aaa_prec, aaa_apply_stats = build_cached_aaa_laplace_inverse(Phi, Ginv)

    setup_aaa = coarse_inverse_setup_s
    if not laplace_cache_existed:
        setup_aaa += cache_meta["build_time_s"]
    aaa_metrics = run_fgmres(
        "FGMRES + AAA(L)",
        H,
        rhs,
        psi_ref,
        aaa_prec,
        setup_time_s=setup_aaa,
        rtol=args.rtol,
        maxiter=args.maxiter,
        restart=args.restart,
        extra={
            "coarse_rank": coarse_stats["coarse_rank"],
        },
    )
    if aaa_apply_stats["apply_calls"] > 0:
        aaa_metrics.extra["prec_calls"] = aaa_apply_stats["apply_calls"]
        aaa_metrics.extra["prec_avg_ms"] = (
            1.0e3
            * (
                aaa_apply_stats["project_time_s"]
                + aaa_apply_stats["coarse_time_s"]
                + aaa_apply_stats["reconstruct_time_s"]
            )
            / aaa_apply_stats["apply_calls"]
        )

    t0 = time.perf_counter()
    if args.pyamg == "rs":
        ml = pyamg.ruge_stuben_solver(H)
    else:
        ml = pyamg.smoothed_aggregation_solver(H)
    setup_pyamg = time.perf_counter() - t0
    pyamg_metrics = run_fgmres(
        f"FGMRES + {args.pyamg.upper()}",
        H,
        rhs,
        psi_ref,
        ml.aspreconditioner(cycle="V"),
        setup_time_s=setup_pyamg,
        rtol=args.rtol,
        maxiter=args.maxiter,
        restart=args.restart,
        extra={
            "levels": float(len(ml.levels)),
            "opcx": float(ml.operator_complexity()),
        },
    )

    print(f"Laplace coarse cache: {laplace_cache_path}")
    print(
        f"  build_time={cache_meta['build_time_s']:.3f}s "
        f"k_basis={int(cache_meta['k_basis'])} "
        f"row_block_size={int(cache_meta['row_block_size'])} "
        f"laplace_nnz={int(cache_meta['laplace_nnz'])}"
    )
    print(
        f"  coarse eigs in [{coarse_stats['coarse_eval_min']:.3e}, "
        f"{coarse_stats['coarse_eval_max']:.3e}], "
        f"cutoff={coarse_stats['coarse_cutoff']:.3e}, "
        f"rank={int(coarse_stats['coarse_rank'])}"
    )
    print_metrics(aaa_metrics)
    print_metrics(pyamg_metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
