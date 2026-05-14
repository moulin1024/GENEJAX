#!/usr/bin/env python3
"""Assemble a streamed AAA-Lightning coarse matrix for the transformed problem.

This script consumes the step-1 transformed ampere-like Schrödinger problem and
builds the reduced Galerkin system

    G = Phi^* H Phi
    r = Phi^* s

without materialising the full active-point basis matrix ``Phi``.  The basis is
evaluated in row blocks and halo columns only, which keeps memory bounded by the
block size rather than the full active-set size.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent / "LARS"))
    sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "LARS"))

from aaa_lightning_diagnostic import aaa_poles_for_district, load_geometry
from pylars import VAevalR0, VAorthog


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transform-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "ampere_like_schrodinger_step1",
        help="Directory containing H_schrodinger.npz and transform_data.npz.",
    )
    parser.add_argument(
        "--geometry-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "ampere_like",
        help="Directory containing multigrid.nc for the boundary geometry.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "ampere_like_schrodinger_step1" / "aaa_coarse_matrix.npz",
        help="Output .npz file for the reduced coarse matrix and rhs.",
    )
    parser.add_argument("--poly-degree", type=int, default=24)
    parser.add_argument("--laurent-degree", type=int, default=16)
    parser.add_argument("--aaa-rtol", type=float, default=1.0e-8)
    parser.add_argument("--max-poles-per-district", type=int, default=24)
    parser.add_argument("--inner-district", type=int, default=813)
    parser.add_argument(
        "--row-block-size",
        type=int,
        default=16384,
        help="Number of active rows to process per streamed block.",
    )
    return parser.parse_args()


def build_basis(
    geometry_dir: Path,
    *,
    poly_degree: int,
    laurent_degree: int,
    aaa_rtol: float,
    max_poles_per_district: int,
    inner_district: int,
) -> tuple[list[np.ndarray], list[np.ndarray], complex, np.ndarray, np.ndarray]:
    geom = load_geometry(geometry_dir)
    z_all = geom["z_all"]
    district = geom["district"]
    bnd_idx = geom["bnd_idx"]
    z_b = z_all[bnd_idx]
    d_b = district[bnd_idx]
    distinct = sorted(np.unique(d_b).tolist())

    z_inner_b = z_b[d_b == inner_district]
    if z_inner_b.size == 0:
        raise RuntimeError(f"District {inner_district} not present on boundary.")
    z0 = complex(np.mean(z_inner_b.real), np.mean(z_inner_b.imag))

    centroid = complex(np.mean(z_b.real), np.mean(z_b.imag))
    rmax = float(np.max(np.abs(z_b - centroid)))
    pole_groups: list[np.ndarray] = []
    pole_counts: list[int] = []
    for district_value in distinct:
        zv = z_b[d_b == district_value]
        if zv.size < 8:
            pole_groups.append(np.empty(0, dtype=complex))
            pole_counts.append(0)
            continue
        poles = aaa_poles_for_district(
            zv,
            rtol=aaa_rtol,
            max_poles=max_poles_per_district,
            domain_centroid=centroid,
            domain_radius=rmax,
        )
        pole_groups.append(poles)
        pole_counts.append(int(poles.size))

    t0 = time.perf_counter()
    Hes = VAorthog(
        z_b,
        int(poly_degree),
        Pol=pole_groups,
        ctrs=[z0],
        nls=[int(laurent_degree)],
    )
    setup_s = time.perf_counter() - t0
    return Hes, pole_groups, z0, np.asarray(distinct, dtype=np.int32), np.asarray(pole_counts, dtype=np.int32), setup_s


def assemble_streamed_galerkin(
    H: sparse.csr_matrix,
    s: np.ndarray,
    z_active: np.ndarray,
    *,
    Hes: list[np.ndarray],
    pole_groups: list[np.ndarray],
    z0: complex,
    row_block_size: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    n = H.shape[0]
    if s.shape[0] != n or z_active.shape[0] != n:
        raise ValueError("H, s, and z_active sizes are inconsistent.")

    basis_probe = VAevalR0(z_active[:1], Hes, Pol=pole_groups, ctrs=[z0])
    k_basis = basis_probe.shape[1]
    G = np.zeros((k_basis, k_basis), dtype=np.complex128)
    r = np.zeros(k_basis, dtype=np.complex128)

    t_eval_rows = 0.0
    t_eval_cols = 0.0
    t_sparse = 0.0
    t_dense = 0.0
    max_cols_needed = 0

    for row0 in range(0, n, row_block_size):
        row1 = min(row0 + row_block_size, n)
        cols_needed = np.unique(H.indices[H.indptr[row0]:H.indptr[row1]])
        max_cols_needed = max(max_cols_needed, int(cols_needed.size))

        t0 = time.perf_counter()
        Phi_rows = VAevalR0(z_active[row0:row1], Hes, Pol=pole_groups, ctrs=[z0])
        t_eval_rows += time.perf_counter() - t0

        if cols_needed.size == (row1 - row0) and np.array_equal(
            cols_needed, np.arange(row0, row1, dtype=cols_needed.dtype)
        ):
            Phi_cols = Phi_rows
        else:
            t0 = time.perf_counter()
            Phi_cols = VAevalR0(z_active[cols_needed], Hes, Pol=pole_groups, ctrs=[z0])
            t_eval_cols += time.perf_counter() - t0

        t0 = time.perf_counter()
        H_sub = H[row0:row1, :][:, cols_needed].tocsr()
        Y = H_sub @ Phi_cols
        t_sparse += time.perf_counter() - t0

        t0 = time.perf_counter()
        G += Phi_rows.conj().T @ Y
        r += Phi_rows.conj().T @ s[row0:row1]
        t_dense += time.perf_counter() - t0

    stats = {
        "k_basis": float(k_basis),
        "t_eval_rows_s": float(t_eval_rows),
        "t_eval_cols_s": float(t_eval_cols),
        "t_sparse_s": float(t_sparse),
        "t_dense_s": float(t_dense),
        "max_cols_needed": float(max_cols_needed),
    }
    return G, r, stats


def main() -> int:
    args = parse_args()
    transform_dir = args.transform_dir.resolve()
    geometry_dir = args.geometry_dir.resolve()
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    H = sparse.load_npz(transform_dir / "H_schrodinger.npz").tocsr()
    transform = np.load(transform_dir / "transform_data.npz")
    s = np.asarray(transform["schrodinger_rhs"], dtype=np.float64)
    z_active = np.asarray(transform["z_active"], dtype=np.complex128)

    Hes, pole_groups, z0, districts, pole_counts, basis_setup_s = build_basis(
        geometry_dir,
        poly_degree=args.poly_degree,
        laurent_degree=args.laurent_degree,
        aaa_rtol=args.aaa_rtol,
        max_poles_per_district=args.max_poles_per_district,
        inner_district=args.inner_district,
    )

    t0 = time.perf_counter()
    G, r, stats = assemble_streamed_galerkin(
        H,
        s,
        z_active,
        Hes=Hes,
        pole_groups=pole_groups,
        z0=z0,
        row_block_size=int(args.row_block_size),
    )
    assemble_s = time.perf_counter() - t0

    herm_err_raw = float(np.max(np.abs(G - G.conj().T)))
    G = 0.5 * (G + G.conj().T)
    herm_err = float(np.max(np.abs(G - G.conj().T)))
    np.savez_compressed(
        output_path,
        G=G,
        r=r,
        z0=np.asarray(z0, dtype=np.complex128),
        districts=districts,
        pole_counts=pole_counts,
        row_block_size=np.int64(args.row_block_size),
        poly_degree=np.int64(args.poly_degree),
        laurent_degree=np.int64(args.laurent_degree),
        aaa_rtol=np.float64(args.aaa_rtol),
        max_poles_per_district=np.int64(args.max_poles_per_district),
        basis_setup_s=np.float64(basis_setup_s),
        assemble_s=np.float64(assemble_s),
        hermitian_error_raw=np.float64(herm_err_raw),
        hermitian_error=np.float64(herm_err),
        **{key: np.float64(val) for key, val in stats.items()},
    )

    print("AAA coarse assembly")
    print(f"  H shape             : {H.shape}")
    print(f"  basis size          : {int(stats['k_basis'])}")
    print(f"  pole counts         : {pole_counts.tolist()}")
    print(f"  row block size      : {args.row_block_size}")
    print(f"  basis setup         : {basis_setup_s:.2f}s")
    print(f"  streamed assembly   : {assemble_s:.2f}s")
    print(f"  eval rows           : {stats['t_eval_rows_s']:.2f}s")
    print(f"  eval halo cols      : {stats['t_eval_cols_s']:.2f}s")
    print(f"  sparse applies      : {stats['t_sparse_s']:.2f}s")
    print(f"  dense accum         : {stats['t_dense_s']:.2f}s")
    print(f"  max halo size       : {int(stats['max_cols_needed'])}")
    print(f"  coarse herm err raw : {herm_err_raw:.3e}")
    print(f"  coarse herm err     : {herm_err:.3e}")
    print(f"Wrote coarse matrix to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
