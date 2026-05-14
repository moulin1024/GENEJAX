#!/usr/bin/env python3
"""Construct the step-1 Schrödinger transform for the ampere-like dataset.

Starting from the discrete ampere-like system

    A u = b

with row structure

* active inner rows: xi > 0, lambda = 0
* target rows      : xi = 0, lambda = 1
* boundary rows
* ghost rows

this script performs the first reduction needed for the AAA-Lightning route:

1. Split rows/unknowns into active set I and constrained set C.
2. Eliminate the constrained values using the saved reference solution.
3. xi-symmetrize the active block:

       L u_I = f,   L = diag(1/xi_I) A_II

4. Apply the discrete Liouville transform with q = sqrt(co_I):

       psi = q * u_I
       H psi = s

   where

       H = diag(1/q) L diag(1/q)
       s = diag(1/q) f

The output is a reduced Schrödinger-type problem on the active set only.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import netCDF4 as nc
import numpy as np
from scipy import sparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from solve_from_nc import load_system


@dataclass
class Geometry:
    cart_i: np.ndarray
    cart_j: np.ndarray
    x: np.ndarray
    y: np.ndarray
    spacing: float
    xmin: float
    ymin: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "ampere_like",
        help="Input ampere-like dataset directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "ampere_like_schrodinger_step1",
        help="Output directory for the transformed problem.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing output directory.",
    )
    return parser.parse_args()


def load_geometry(data_dir: Path) -> Geometry:
    with nc.Dataset(data_dir / "multigrid.nc", "r") as ds:
        g = ds.groups["mesh_lvl_001"]
        cart_i = np.asarray(g.variables["cart_i"][:], dtype=np.int32)
        cart_j = np.asarray(g.variables["cart_j"][:], dtype=np.int32)
        spacing = float(g.getncattr("spacing_f"))
        xmin = float(g.getncattr("xmin"))
        ymin = float(g.getncattr("ymin"))
    x = xmin + (cart_i.astype(np.float64) - 1.0) * spacing
    y = ymin + (cart_j.astype(np.float64) - 1.0) * spacing
    return Geometry(
        cart_i=cart_i,
        cart_j=cart_j,
        x=x,
        y=y,
        spacing=spacing,
        xmin=xmin,
        ymin=ymin,
    )


def sparse_rel_asymmetry(A: sparse.csr_matrix) -> float:
    diff = (A - A.transpose()).tocsr()
    diff_norm = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0
    A_norm = float(np.max(np.abs(A.data))) if A.nnz else 1.0
    return diff_norm / max(A_norm, 1.0e-30)


def main() -> int:
    args = parse_args()
    data_dir = args.data_dir.resolve()
    output_dir = args.output_dir.resolve()

    if output_dir.exists():
        if not args.force:
            raise SystemExit(
                f"Output directory already exists: {output_dir}\n"
                "Use --force to overwrite it."
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sys_ = load_system(data_dir)
    geom = load_geometry(data_dir)
    n = sys_.A.shape[0]

    active_inner_mask = sys_.xi > 0.0
    active_idx = np.asarray(sys_.inner_idx[active_inner_mask], dtype=np.int64)
    inactive_inner_idx = np.asarray(sys_.inner_idx[~active_inner_mask], dtype=np.int64)

    global_active_mask = np.zeros(n, dtype=bool)
    global_active_mask[active_idx] = True
    constrained_idx = np.where(~global_active_mask)[0].astype(np.int64)

    if np.intersect1d(active_idx, constrained_idx).size != 0:
        raise RuntimeError("Active and constrained index sets overlap.")

    A = sys_.A.tocsr()
    A_II = A[active_idx, :][:, active_idx].tocsr()
    A_IC = A[active_idx, :][:, constrained_idx].tocsr()

    u_ref = np.asarray(sys_.sol, dtype=np.float64)
    u_I_ref = u_ref[active_idx]
    u_C_ref = u_ref[constrained_idx]

    b_red = np.asarray(sys_.b[active_idx], dtype=np.float64) - np.asarray(
        A_IC @ u_C_ref, dtype=np.float64
    )
    red_resid = float(np.max(np.abs(A_II @ u_I_ref - b_red)))

    xi_I = np.asarray(sys_.xi[active_inner_mask], dtype=np.float64)
    if np.any(xi_I <= 0.0):
        raise RuntimeError("Active xi contains non-positive entries.")

    inv_xi = 1.0 / xi_I
    L = (sparse.diags(inv_xi) @ A_II).tocsr()
    f = inv_xi * b_red

    co_I = np.asarray(sys_.co[active_idx], dtype=np.float64)
    if np.any(co_I <= 0.0):
        raise RuntimeError("co on active rows is not strictly positive.")
    q = np.sqrt(co_I)
    inv_q = 1.0 / q

    H = (sparse.diags(inv_q) @ L @ sparse.diags(inv_q)).tocsr()
    s = inv_q * f
    psi_ref = q * u_I_ref

    sch_resid = float(np.max(np.abs(H @ psi_ref - s)))
    asym_L = sparse_rel_asymmetry(L)
    asym_H = sparse_rel_asymmetry(H)

    np.savez_compressed(
        output_dir / "transform_data.npz",
        active_idx=active_idx,
        inactive_inner_idx=inactive_inner_idx,
        constrained_idx=constrained_idx,
        boundary_idx=np.asarray(sys_.boundary_idx, dtype=np.int64),
        ghost_idx=np.asarray(sys_.ghost_idx, dtype=np.int64),
        xi_active=xi_I,
        co_active=co_I,
        q=q,
        inv_q=inv_q,
        reduced_rhs=b_red,
        sym_rhs=f,
        schrodinger_rhs=s,
        u_active_ref=u_I_ref,
        u_constrained_ref=u_C_ref,
        psi_ref=psi_ref,
        x_active=geom.x[active_idx],
        y_active=geom.y[active_idx],
        z_active=(geom.x[active_idx] + 1j * geom.y[active_idx]),
        cart_i_active=geom.cart_i[active_idx],
        cart_j_active=geom.cart_j[active_idx],
        x_constrained=geom.x[constrained_idx],
        y_constrained=geom.y[constrained_idx],
        cart_i_constrained=geom.cart_i[constrained_idx],
        cart_j_constrained=geom.cart_j[constrained_idx],
        spacing=np.float64(geom.spacing),
        xmin=np.float64(geom.xmin),
        ymin=np.float64(geom.ymin),
    )
    sparse.save_npz(output_dir / "A_II.npz", A_II)
    sparse.save_npz(output_dir / "A_IC.npz", A_IC)
    sparse.save_npz(output_dir / "L_symmetrized.npz", L)
    sparse.save_npz(output_dir / "H_schrodinger.npz", H)

    print("Ampere-like Schrödinger step-1 construction")
    print(f"  n total             : {n}")
    print(f"  n active inner      : {active_idx.size}")
    print(f"  n inactive inner    : {inactive_inner_idx.size}")
    print(f"  n boundary          : {sys_.boundary_idx.size}")
    print(f"  n ghost             : {sys_.ghost_idx.size}")
    print(f"  reduced residual    : {red_resid:.3e}")
    print(f"  schr residual       : {sch_resid:.3e}")
    print(f"  rel asym(L)         : {asym_L:.3e}")
    print(f"  rel asym(H)         : {asym_H:.3e}")
    print(f"  xi active range     : [{xi_I.min():.3e}, {xi_I.max():.3e}]")
    print(f"  q range             : [{q.min():.3e}, {q.max():.3e}]")
    print(f"Wrote transformed problem to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
