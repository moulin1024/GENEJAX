#!/usr/bin/env python3
"""Run p-refinement MMS on unrefined all-face GLL mesh bundles."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from spectrax.mesh.gll import build_gll_mesh, list_faces, write_bundle_h5  # noqa: E402
from spectrax.mesh.mms import build_system, solve_gmres, write_output  # noqa: E402

_cache_root = Path(os.environ.get("PACCX_MPL_CACHE", tempfile.gettempdir())) / "paccx_mpl_cache"
(_cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
(_cache_root / "xdg").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))

import matplotlib.pyplot as plt


def parse_orders(value: str) -> list[int]:
    if ":" in value:
        start, end = [int(item) for item in value.split(":", 1)]
        if end < start:
            raise argparse.ArgumentTypeError("order range end must be >= start")
        return list(range(start, end + 1))
    orders = [int(item) for item in value.split(",") if item]
    if not orders:
        raise argparse.ArgumentTypeError("empty order list")
    return orders


def write_convergence_plot(path: Path, rows: list[dict[str, float]]) -> None:
    orders = np.asarray([row["order"] for row in rows], dtype=float)
    rel_l2 = np.asarray([row["rel_l2"] for row in rows], dtype=float)
    max_abs = np.asarray([row["max_abs_error"] for row in rows], dtype=float)
    iterations = np.asarray([row["iterations"] for row in rows], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), dpi=220, constrained_layout=True)
    axes[0].semilogy(orders, rel_l2, "o-", label="relative L2")
    axes[0].semilogy(orders, max_abs, "s-", label="max abs")
    axes[0].set_xlabel("SEM order p")
    axes[0].set_ylabel("MMS error")
    axes[0].set_title("p-refinement error")
    axes[0].grid(True, which="both", lw=0.35)
    axes[0].legend()

    axes[1].plot(orders, iterations, "o-", color="tab:purple")
    axes[1].set_xlabel("SEM order p")
    axes[1].set_ylabel("GMRES iterations")
    axes[1].set_title("solver iterations")
    axes[1].grid(True, lw=0.35)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--orders", type=parse_orders, default=parse_orders("4:12"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--preconditioner", choices=("none", "jacobi", "block-jacobi", "block-pmg", "global-pmg", "lor-amg"), default="block-jacobi")
    parser.add_argument("--pmg-coarse-order", type=int, default=6)
    parser.add_argument("--pmg-smoother-sweeps", type=int, default=4)
    parser.add_argument("--pmg-smoother-omega", type=float, default=0.75)
    parser.add_argument("--pmg-coarse-solver", choices=("sparse-direct", "sparse-cg", "matrix-free-cg"), default="sparse-direct")
    parser.add_argument("--pmg-coarse-rtol", type=float, default=1.0e-10)
    parser.add_argument("--pmg-coarse-maxiter", type=int)
    parser.add_argument("--rtol", type=float, default=1.0e-10)
    parser.add_argument("--maxiter", type=int, default=900)
    parser.add_argument("--restart", type=int, default=100)
    parser.add_argument("--merge-tolerance", type=float, default=1.0e-10)
    args = parser.parse_args()

    output_dir = args.output_dir or args.partition.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    faces = list_faces(args.partition)
    rows: list[dict[str, float]] = []
    for order in args.orders:
        quadrature_order = max(12, order + 6)
        mesh_path = output_dir / f"gll_mesh_p{order}_arclength_harmonic.h5"
        mms_path = output_dir / f"gll_mesh_p{order}_arclength_harmonic_mms.h5"
        meshes = {
            face: build_gll_mesh(args.partition, face, order, side_parameter="arclength", smoothing="harmonic")
            for face in faces
        }
        write_bundle_h5(
            mesh_path,
            meshes,
            source=args.partition,
            order=order,
            side_parameter="arclength",
            smoothing="harmonic",
        )
        system = build_system(mesh_path, quadrature_order=quadrature_order, merge_tolerance=args.merge_tolerance)
        result = solve_gmres(
            system,
            args.preconditioner,
            args.rtol,
            args.maxiter,
            args.restart,
            pmg_coarse_order=args.pmg_coarse_order,
            pmg_smoother_sweeps=args.pmg_smoother_sweeps,
            pmg_smoother_omega=args.pmg_smoother_omega,
            pmg_coarse_solver=args.pmg_coarse_solver,
            pmg_coarse_rtol=args.pmg_coarse_rtol,
            pmg_coarse_maxiter=args.pmg_coarse_maxiter,
        )
        namespace = argparse.Namespace(mesh=mesh_path, quadrature_order=quadrature_order)
        write_output(mms_path, system, result, namespace)
        row = {
            "order": order,
            "quadrature_order": quadrature_order,
            "blocks": len(system.blocks),
            "global_nodes": int(system.exact_global.size),
            "free_nodes": int(system.free_ids.size),
            "rel_l2": float(result["rel_l2"]),
            "max_abs_error": float(result["max_abs_error"]),
            "iterations": int(result["iterations"]),
            "final_residual": float(result["final_residual"]),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    csv_path = output_dir / "gll_p_refinement_mms.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path = output_dir / "gll_p_refinement_mms.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    plot_path = output_dir / "gll_p_refinement_mms.png"
    write_convergence_plot(plot_path, rows)
    print(json.dumps({"csv": str(csv_path), "json": str(json_path), "plot": str(plot_path), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
