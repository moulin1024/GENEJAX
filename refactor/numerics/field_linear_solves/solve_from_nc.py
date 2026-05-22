#!/usr/bin/env python3
"""Load a PAccX NetCDF linear system and solve it with the refactor executors.

This is the refactor-package counterpart of ``paccx_py.solve_from_nc``. It
loads the CSR matrix and metadata emitted by the PAccX/Parallax pipeline,
applies the same preprocessing used by the prototype script, then delegates
the actual solve to ``refactor.numerics.field_linear_solves.cpu_executor`` or
``refactor.numerics.field_linear_solves.gpu_executor``.

Expected files under ``--data-dir``:

* ``hcsrs.nc``: group ``/hcsr_lvl001/`` with CSR arrays ``i``, ``j``, ``val``
* ``helmholtz_data.nc``: ``xi``, ``co``, ``lambda``, ``rhs``, ``sol``, ``guess``
* ``multigrid.nc``: group ``/mesh_lvl_001/`` with point classifications
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy import sparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from refactor.numerics.field_linear_solves.cpu_executor import solve_csr_pyamg_fgmres
from refactor.numerics.field_linear_solves.gpu_executor import solve_csr_amgx


@dataclass(frozen=True)
class NetcdfSystem:
    A: sparse.csr_matrix
    b: np.ndarray
    sol: np.ndarray
    guess: np.ndarray
    inner_idx: np.ndarray
    boundary_idx: np.ndarray
    ghost_idx: np.ndarray
    xi: np.ndarray
    co: np.ndarray
    lambda_: np.ndarray


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _load_csr(path: Path, level: int = 1) -> sparse.csr_matrix:
    with nc.Dataset(path, "r") as ds:
        group = ds.groups[f"hcsr_lvl{level:03d}"]
        indptr = np.asarray(group.variables["i"][:], dtype=np.int32)
        indices = np.asarray(group.variables["j"][:], dtype=np.int32)
        data = np.asarray(group.variables["val"][:], dtype=np.float64)

    if indptr[0] == 1:
        indptr = indptr - 1
        indices = indices - 1
    elif indptr[0] != 0:
        raise ValueError(f"Unsupported CSR base index: indptr[0]={indptr[0]}")

    n = int(indptr.size - 1)
    return sparse.csr_matrix((data, indices, indptr), shape=(n, n)).tocsr()


def _load_helmholtz(path: Path) -> dict[str, np.ndarray]:
    with nc.Dataset(path, "r") as ds:
        return {
            key: np.asarray(ds.variables[key][:], dtype=np.float64)
            for key in ("xi", "co", "lambda", "rhs", "sol", "guess")
        }


def _load_mesh_indices(path: Path, level: int = 1) -> dict[str, np.ndarray]:
    with nc.Dataset(path, "r") as ds:
        group = ds.groups[f"mesh_lvl_{level:03d}"]
        return {
            "inner": np.asarray(group.variables["inner_indices"][:], dtype=np.int64) - 1,
            "boundary": np.asarray(group.variables["boundary_indices"][:], dtype=np.int64) - 1,
            "ghost": np.asarray(group.variables["ghost_indices"][:], dtype=np.int64) - 1,
        }


def load_netcdf_system(data_dir: Path) -> NetcdfSystem:
    data_dir = Path(data_dir)
    A = _load_csr(data_dir / "hcsrs.nc")
    helmholtz = _load_helmholtz(data_dir / "helmholtz_data.nc")
    mesh = _load_mesh_indices(data_dir / "multigrid.nc")
    return NetcdfSystem(
        A=A,
        b=helmholtz["rhs"],
        sol=helmholtz["sol"],
        guess=helmholtz["guess"],
        inner_idx=mesh["inner"],
        boundary_idx=mesh["boundary"],
        ghost_idx=mesh["ghost"],
        xi=helmholtz["xi"],
        co=helmholtz["co"],
        lambda_=helmholtz["lambda"],
    )


def xi_symmetrize(
    A: sparse.csr_matrix,
    b: np.ndarray,
    inner_idx: np.ndarray,
    xi: np.ndarray,
    *,
    rel_tol: float = 1.0e-12,
) -> tuple[sparse.csr_matrix, np.ndarray, int]:
    """Left-scale inner rows by ``1 / xi`` to recover the symmetric form."""

    if inner_idx.size != xi.size:
        raise ValueError(f"inner_idx size {inner_idx.size} != xi size {xi.size}")

    xi_abs_max = float(np.max(np.abs(xi)))
    if xi_abs_max == 0.0:
        raise ValueError("xi is identically zero.")

    threshold = float(rel_tol) * xi_abs_max
    too_small = np.abs(xi) < threshold
    scale = np.ones(A.shape[0], dtype=np.float64)
    safe = ~too_small
    scale[inner_idx[safe]] = 1.0 / xi[safe]

    if too_small.any():
        small_rows = inner_idx[too_small]
        small_diag = np.asarray(A.diagonal(), dtype=np.float64)[small_rows]
        if np.any(np.abs(small_diag) <= 1.0e-30):
            raise ValueError("Inner row with near-zero xi also has zero diagonal.")
        scale[small_rows] = 1.0 / small_diag

    return (sparse.diags(scale) @ A).tocsr(), scale * np.asarray(b, dtype=np.float64), int(too_small.sum())


def flip_negative_diagonal_rows(
    A: sparse.csr_matrix,
    b: np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray, int]:
    diag = np.asarray(A.diagonal(), dtype=np.float64)
    negative = diag < 0.0
    if not negative.any():
        return A, b, 0
    sign = np.where(negative, -1.0, 1.0)
    return (sparse.diags(sign) @ A).tocsr(), sign * b, int(negative.sum())


def prune_identity_ghost_rows(
    A: sparse.csr_matrix,
    b: np.ndarray,
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    A = A.tocsr()
    nnz_per_row = np.diff(A.indptr)
    diag = np.asarray(A.diagonal(), dtype=np.float64)
    identity = (nnz_per_row == 1) & np.isclose(diag, 1.0)
    if not identity.any():
        return A, b, np.ones(A.shape[0], dtype=bool)

    identity_idx = np.where(identity)[0]
    known_values = b[identity_idx]
    contribution = A.tocsc()[:, identity_idx] @ known_values
    b_updated = np.asarray(b, dtype=np.float64) - contribution
    keep = ~identity
    return A[keep, :][:, keep].tocsr(), b_updated[keep], keep


def report_matrix(A: sparse.csr_matrix, label: str) -> None:
    asymmetry = abs(A - A.transpose()).max() / max(abs(A).max(), 1.0e-30)
    diag = np.asarray(A.diagonal(), dtype=np.float64)
    print(
        f"  {label:24s} asym={asymmetry:.3e} "
        f"diag=[{diag.min():.3e}, {diag.max():.3e}] "
        f"neg_diag={int((diag < 0.0).sum())}"
    )


def scale_rhs_by_norm(b: np.ndarray) -> tuple[np.ndarray, float]:
    norm = float(np.linalg.norm(b))
    if norm <= 0.0:
        return np.asarray(b, dtype=np.float64), 1.0
    return np.asarray(b, dtype=np.float64) / norm, norm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=_repo_root() / "paccx_py" / "data",
        help="Directory containing hcsrs.nc, helmholtz_data.nc, and multigrid.nc.",
    )
    parser.add_argument("--rtol", type=float, default=1.0e-12)
    parser.add_argument("--maxiter", type=int, default=400)
    parser.add_argument("--restart", type=int, default=30)
    parser.add_argument(
        "--backend",
        choices=("cpu-pyamg", "gpu-amgx"),
        default="cpu-pyamg",
    )
    parser.add_argument(
        "--amg",
        choices=("smoothed_aggregation", "ruge_stuben"),
        default="smoothed_aggregation",
        help="PyAMG preconditioner used by the CPU backend.",
    )
    parser.add_argument(
        "--amgx-config",
        type=Path,
        default=_repo_root() / "amgx_config.json",
    )
    parser.add_argument("--amgx-mode", default="dDDI")
    parser.add_argument("--gpu-device-index", type=int, default=0)
    parser.add_argument("--no-xi", dest="xi_sym", action="store_false")
    parser.add_argument("--no-flip-neg-diag", dest="flip_neg_diag", action="store_false")
    parser.add_argument("--no-prune-ghost", dest="prune_ghost", action="store_false")
    parser.set_defaults(xi_sym=True, flip_neg_diag=True, prune_ghost=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    system = load_netcdf_system(args.data_dir)
    A = system.A
    b = np.asarray(system.b, dtype=np.float64).copy()
    sol = np.asarray(system.sol, dtype=np.float64)

    consistency = float(np.linalg.norm(A @ sol - b) / max(np.linalg.norm(b), 1.0e-30))
    print(
        f"Loaded system: n={A.shape[0]}, nnz={A.nnz}, "
        f"||A@sol-b||/||b||={consistency:.3e}"
    )
    print(
        f"  inner={system.inner_idx.size}, boundary={system.boundary_idx.size}, "
        f"ghost={system.ghost_idx.size}"
    )

    print("\n=== preprocessing ===")
    report_matrix(A, "raw")

    if args.xi_sym:
        A, b, n_degenerate = xi_symmetrize(A, b, system.inner_idx, system.xi)
        if n_degenerate:
            print(f"  xi-symmetrize scaled {n_degenerate} near-zero xi rows by diagonal")
        report_matrix(A, "after xi")

    if args.flip_neg_diag:
        A, b, n_flipped = flip_negative_diagonal_rows(A, b)
        print(f"  sign-flipped {n_flipped} negative-diagonal rows")
        report_matrix(A, "after sign flip")

    sol_reduced = sol
    if args.prune_ghost:
        n_before = A.shape[0]
        A, b, keep_mask = prune_identity_ghost_rows(A, b)
        sol_reduced = sol[keep_mask]
        print(f"  pruned {n_before - A.shape[0]} identity rows")
        report_matrix(A, "after prune")

    reduced_consistency = float(np.linalg.norm(A @ sol_reduced - b) / max(np.linalg.norm(b), 1.0e-30))
    print(f"  ||A_red@sol_red-b_red||/||b_red||={reduced_consistency:.3e}")

    b_unscaled = b.copy()
    b, rhs_scale = scale_rhs_by_norm(b)
    print(f"  rhs scaling factor: 1 / {rhs_scale:.3e}")

    print("\n=== solve ===")
    if args.backend == "cpu-pyamg":
        result = solve_csr_pyamg_fgmres(
            A,
            b,
            amg=args.amg,
            tol=args.rtol,
            maxiter=args.maxiter,
            restart=args.restart,
        )
    else:
        result = solve_csr_amgx(
            A,
            b,
            tol=args.rtol,
            maxiter=args.maxiter,
            amgx_mode=args.amgx_mode,
            amgx_config=args.amgx_config.resolve() if args.amgx_config is not None else None,
            gpu_device_index=args.gpu_device_index,
        )

    x = rhs_scale * np.asarray(result.solution, dtype=np.float64)
    relres = float(np.linalg.norm(A @ x - b_unscaled) / max(np.linalg.norm(b_unscaled), 1.0e-30))
    solerr = float(np.linalg.norm(x - sol_reduced) / max(np.linalg.norm(sol_reduced), 1.0e-30))
    print(
        f"  backend={args.backend} elapsed={result.elapsed_s:.3f}s "
        f"iters={result.iterations} info={result.info} "
        f"relres={relres:.3e} ||x-sol||/||sol||={solerr:.3e}"
    )
    return int(result.info != 0)


if __name__ == "__main__":
    raise SystemExit(main())
