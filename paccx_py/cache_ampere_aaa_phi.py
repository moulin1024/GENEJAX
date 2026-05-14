#!/usr/bin/env python3
"""Cache the active AAA-Lightning basis Phi offline for the ampere problem.

This builds the same active-set basis used by the transformed Schrödinger
problem and writes it to disk as a dense array

    Phi_active.npy

so later online stages can form reduced right-hand sides or reconstruct
solutions without reevaluating the AAA basis at every active point.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from numpy.lib.format import open_memmap

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.path.insert(0, str(Path(__file__).resolve().parent / "LARS"))
    sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "LARS"))

from assemble_ampere_aaa_coarse import build_basis
from pylars import VAevalR0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transform-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "ampere_like_schrodinger_step1",
        help="Directory containing transform_data.npz.",
    )
    parser.add_argument(
        "--geometry-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "ampere_like",
        help="Directory containing multigrid.nc for the AAA boundary geometry.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "ampere_like_schrodinger_step1" / "Phi_active.npy",
        help="Output .npy file for the cached complex basis.",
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
        help="Number of active points to evaluate per block while writing Phi.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    transform_dir = args.transform_dir.resolve()
    geometry_dir = args.geometry_dir.resolve()
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    transform = np.load(transform_dir / "transform_data.npz")
    z_active = np.asarray(transform["z_active"], dtype=np.complex128)
    n_active = int(z_active.size)

    Hes, pole_groups, z0, districts, pole_counts, basis_setup_s = build_basis(
        geometry_dir,
        poly_degree=args.poly_degree,
        laurent_degree=args.laurent_degree,
        aaa_rtol=args.aaa_rtol,
        max_poles_per_district=args.max_poles_per_district,
        inner_district=args.inner_district,
    )

    phi_probe = VAevalR0(z_active[:1], Hes, Pol=pole_groups, ctrs=[z0])
    k_basis = int(phi_probe.shape[1])
    phi_mem = open_memmap(output_path, mode="w+", dtype=np.complex128, shape=(n_active, k_basis))

    t0 = time.perf_counter()
    for row0 in range(0, n_active, int(args.row_block_size)):
        row1 = min(row0 + int(args.row_block_size), n_active)
        phi_mem[row0:row1, :] = VAevalR0(z_active[row0:row1], Hes, Pol=pole_groups, ctrs=[z0])
    phi_mem.flush()
    cache_s = time.perf_counter() - t0

    meta_path = output_path.with_suffix(".meta.npz")
    np.savez_compressed(
        meta_path,
        k_basis=np.int64(k_basis),
        n_active=np.int64(n_active),
        row_block_size=np.int64(args.row_block_size),
        poly_degree=np.int64(args.poly_degree),
        laurent_degree=np.int64(args.laurent_degree),
        aaa_rtol=np.float64(args.aaa_rtol),
        max_poles_per_district=np.int64(args.max_poles_per_district),
        districts=districts,
        pole_counts=pole_counts,
        z0=np.asarray(z0, dtype=np.complex128),
        basis_setup_s=np.float64(basis_setup_s),
        cache_s=np.float64(cache_s),
    )

    size_gib = output_path.stat().st_size / (1024.0 ** 3)
    print("AAA Phi cache")
    print(f"  n active            : {n_active}")
    print(f"  basis size          : {k_basis}")
    print(f"  pole counts         : {pole_counts.tolist()}")
    print(f"  row block size      : {args.row_block_size}")
    print(f"  basis setup         : {basis_setup_s:.2f}s")
    print(f"  cache write         : {cache_s:.2f}s")
    print(f"  file size           : {size_gib:.2f} GiB")
    print(f"  Phi path            : {output_path}")
    print(f"  meta path           : {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
