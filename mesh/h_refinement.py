#!/usr/bin/env python3
"""Run uniform h-refinement MMS from an all-face GLL mesh bundle."""

from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np

from spectrax.solver.multiblock import LocalBlock, MultiBlockSystem, plot_result, solve_multiblock
from spectrax.solver.basis import gll_rule, interpolation_and_derivative_matrix
from spectrax.solver.operator import assemble_rhs, make_sem_operator
from spectrax.solver.single_mms import coefficients_and_rhs, manufactured_solution
from spectrax.solver.types import SemBlock
from spectrax.mesh.mms import (
    block_edges,
    coordinate_key,
    edge_key,
    edge_node_indices,
    parse_pmg_levels,
    sem_block_from_xy,
    solve_gmres,
    write_output,
)

_cache_root = Path(os.environ.get("PACCX_MPL_CACHE", tempfile.gettempdir())) / "paccx_mpl_cache"
(_cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
(_cache_root / "xdg").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))

import matplotlib.pyplot as plt


def natural_face_key(face: str) -> tuple[str, int]:
    prefix = "".join(ch for ch in face if not ch.isdigit())
    suffix = "".join(ch for ch in face if ch.isdigit())
    return prefix, int(suffix or 0)


def parse_levels(value: str) -> list[int]:
    if ":" in value:
        start, end = [int(item) for item in value.split(":", 1)]
        if end < start:
            raise argparse.ArgumentTypeError("level range end must be >= start")
        return list(range(start, end + 1))
    levels = [int(item) for item in value.split(",") if item]
    if not levels:
        raise argparse.ArgumentTypeError("empty level list")
    if any(level < 1 for level in levels):
        raise argparse.ArgumentTypeError("levels must be positive")
    return levels


def read_parent_mesh(mesh: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    blocks = {}
    with h5py.File(mesh, "r") as h5:
        for face in sorted(h5["faces"].keys(), key=natural_face_key):
            group = h5[f"faces/{face}"]
            blocks[face] = (np.asarray(group["x"], dtype=float), np.asarray(group["y"], dtype=float))
    return blocks


def subblock_from_parent(face: str, parent_x: np.ndarray, parent_y: np.ndarray, order: int, h: int, ix: int, iy: int) -> tuple[str, SemBlock]:
    parent_order = parent_x.shape[0] - 1
    parent_nodes = gll_rule(parent_order).x
    child_nodes = gll_rule(order).x
    xi_nodes = (ix + child_nodes) / h
    eta_nodes = (iy + child_nodes) / h
    interp_xi, _ = interpolation_and_derivative_matrix(parent_nodes, xi_nodes)
    interp_eta, _ = interpolation_and_derivative_matrix(parent_nodes, eta_nodes)
    x = interp_xi @ parent_x @ interp_eta.T
    y = interp_xi @ parent_y @ interp_eta.T
    return f"{face}_{ix}_{iy}", sem_block_from_xy(x, y)


def build_h_system(mesh_path: Path, *, order: int, h: int, quadrature_order: int, merge_tolerance: float) -> MultiBlockSystem:
    parent_blocks = read_parent_mesh(mesh_path)
    provisional: list[tuple[str, SemBlock]] = []
    for face, (x, y) in parent_blocks.items():
        for ix in range(h):
            for iy in range(h):
                provisional.append(subblock_from_parent(face, x, y, order, h, ix, iy))

    edge_owners: dict[tuple[tuple[int, int], ...], list[tuple[int, int]]] = {}
    for block_index, (_, block) in enumerate(provisional):
        for edge_position, edge in enumerate(block_edges(block.x, block.y)):
            edge_owners.setdefault(edge_key(edge, merge_tolerance), []).append((block_index, edge_position))

    exterior_masks = [np.zeros(block.x.shape, dtype=bool) for _, block in provisional]
    for owners in edge_owners.values():
        if len(owners) == 1:
            block_index, edge_position = owners[0]
            ii, jj = edge_node_indices(edge_position, order)
            exterior_masks[block_index][ii, jj] = True
        elif len(owners) != 2:
            raise RuntimeError(f"nonmanifold edge with {len(owners)} owners")

    sizes = [block.x.size for _, block in provisional]
    coords = np.concatenate(
        [np.column_stack((block.x.ravel(), block.y.ravel())) for _, block in provisional],
        axis=0,
    )
    keys = np.rint(coords / merge_tolerance).astype(np.int64)
    _, first_indices, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    global_xy = coords[first_indices]
    offsets = np.cumsum([0, *sizes])
    local_maps = [
        inverse[offsets[index] : offsets[index + 1]].reshape(provisional[index][1].x.shape)
        for index in range(len(provisional))
    ]

    n_global = global_xy.shape[0]
    boundary_mask = np.zeros(n_global, dtype=bool)
    rhs_indices = []
    rhs_values = []
    exact_indices = []
    exact_values = []
    boundary_indices = []
    blocks: list[LocalBlock] = []
    for (name, block), exterior, local_to_global in zip(provisional, exterior_masks, local_maps):
        operator = make_sem_operator(block, quadrature_order)
        lam, coeff, rhs = coefficients_and_rhs(operator.x, operator.y)
        exact, _, _, _ = manufactured_solution(block.x, block.y)
        local_rhs = assemble_rhs(operator, rhs)
        local_flat = local_to_global.ravel()
        rhs_indices.append(local_flat)
        rhs_values.append(local_rhs)
        exact_indices.append(local_flat)
        exact_values.append(exact.ravel())
        boundary_indices.append(local_to_global[exterior])
        blocks.append(
            LocalBlock(
                face_id=name,
                block=block,
                operator=operator,
                local_to_global=local_to_global,
                exterior_mask=exterior,
                lambda_values=lam,
                coefficient_values=coeff,
                rhs_values=rhs,
                exact_values=exact,
            )
        )

    all_rhs_indices = np.concatenate(rhs_indices)
    all_exact_indices = np.concatenate(exact_indices)
    rhs_global = np.bincount(all_rhs_indices, weights=np.concatenate(rhs_values), minlength=n_global)
    exact_sum = np.bincount(all_exact_indices, weights=np.concatenate(exact_values), minlength=n_global)
    exact_count = np.bincount(all_exact_indices, minlength=n_global).astype(float)
    if boundary_indices:
        boundary_mask[np.concatenate(boundary_indices)] = True
    exact_global = exact_sum / np.maximum(exact_count, 1.0)
    return MultiBlockSystem(
        blocks=blocks,
        boundary_mask=boundary_mask,
        exact_global=exact_global,
        rhs_global=rhs_global,
        free_ids=np.flatnonzero(~boundary_mask),
        global_x=global_xy[:, 0],
        global_y=global_xy[:, 1],
        topology={},
    )


def write_convergence_plot(path: Path, rows: list[dict[str, float]]) -> None:
    levels = np.asarray([row["h"] for row in rows], dtype=float)
    rel_l2 = np.asarray([row["rel_l2"] for row in rows], dtype=float)
    max_abs = np.asarray([row["max_abs_error"] for row in rows], dtype=float)
    iterations = np.asarray([row["iterations"] for row in rows], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2), dpi=220, constrained_layout=True)
    axes[0].loglog(levels, rel_l2, "o-", base=2, label="relative L2")
    axes[0].loglog(levels, max_abs, "s-", base=2, label="max abs")
    axes[0].set_xlabel("uniform h-refinement level")
    axes[0].set_ylabel("MMS error")
    axes[0].set_title("p=12 h-refinement error")
    axes[0].grid(True, which="both", lw=0.35)
    axes[0].legend()

    axes[1].plot(levels, iterations, "o-", color="tab:purple")
    axes[1].set_xlabel("uniform h-refinement level")
    axes[1].set_ylabel("GMRES iterations")
    axes[1].set_title("solver iterations")
    axes[1].grid(True, lw=0.35)
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--levels", type=parse_levels, default=parse_levels("1:4"))
    parser.add_argument("--order", type=int, default=12)
    parser.add_argument("--quadrature-order", type=int, default=18)
    parser.add_argument("--solver", choices=("cg", "bicgstab", "gmres"), default="gmres")
    parser.add_argument("--preconditioner", choices=("none", "jacobi", "block-jacobi", "block-pmg", "global-pmg", "lor-amg"), default="block-jacobi")
    parser.add_argument("--pmg-coarse-order", type=int, default=6)
    parser.add_argument("--pmg-smoother-sweeps", type=int, default=4)
    parser.add_argument("--pmg-smoother-omega", type=float, default=0.75)
    parser.add_argument("--pmg-coarse-solver", choices=("sparse-direct", "sparse-cg", "matrix-free-cg"), default="sparse-direct")
    parser.add_argument("--pmg-coarse-rtol", type=float, default=1.0e-10)
    parser.add_argument("--pmg-coarse-maxiter", type=int)
    parser.add_argument("--pmg-levels", type=parse_pmg_levels, help="Comma-separated multilevel pMG orders, e.g. 12,6,2.")
    parser.add_argument("--rtol", type=float, default=1.0e-10)
    parser.add_argument("--maxiter", type=int, default=1200)
    parser.add_argument("--restart", type=int, default=120)
    parser.add_argument("--merge-tolerance", type=float, default=1.0e-10)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output_dir = args.output_dir or args.mesh.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, float]] = []
    for h in args.levels:
        system = build_h_system(
            args.mesh,
            order=args.order,
            h=h,
            quadrature_order=args.quadrature_order,
            merge_tolerance=args.merge_tolerance,
        )
        if args.solver in {"cg", "bicgstab"}:
            result = solve_multiblock(
                system,
                args.preconditioner,
                args.rtol,
                args.maxiter,
                pmg_coarse_order=args.pmg_coarse_order,
                pmg_smoother_sweeps=args.pmg_smoother_sweeps,
                pmg_smoother_omega=args.pmg_smoother_omega,
                pmg_coarse_solver=args.pmg_coarse_solver,
                pmg_coarse_rtol=args.pmg_coarse_rtol,
                pmg_coarse_maxiter=args.pmg_coarse_maxiter,
                pmg_levels=args.pmg_levels,
                method=args.solver,
            )
            result["solver"] = args.solver
        else:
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
                pmg_levels=args.pmg_levels,
            )
        output = output_dir / f"{args.mesh.stem}_href{h}_p{args.order}_mms.h5"
        plot = output_dir / f"{args.mesh.stem}_href{h}_p{args.order}_mms.png"
        namespace = argparse.Namespace(mesh=args.mesh, quadrature_order=args.quadrature_order)
        write_output(output, system, result, namespace)
        plot_result(plot, system, result)
        row = {
            "h": h,
            "order": args.order,
            "quadrature_order": args.quadrature_order,
            "sem_elements": len(system.blocks),
            "global_nodes": int(system.exact_global.size),
            "free_nodes": int(system.free_ids.size),
            "rel_l2": float(result["rel_l2"]),
            "max_abs_error": float(result["max_abs_error"]),
            "iterations": int(result["iterations"]),
            "final_residual": float(result["final_residual"]),
            "final_relative_residual": float(result["final_relative_residual"]) if "final_relative_residual" in result else float("nan"),
            "solver": result["solver"],
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    csv_path = output_dir / f"{args.mesh.stem}_p{args.order}_h_refinement_mms.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    json_path = output_dir / f"{args.mesh.stem}_p{args.order}_h_refinement_mms.json"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    plot_path = output_dir / f"{args.mesh.stem}_p{args.order}_h_refinement_mms.png"
    write_convergence_plot(plot_path, rows)
    print(json.dumps({"csv": str(csv_path), "json": str(json_path), "plot": str(plot_path), "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
