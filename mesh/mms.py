#!/usr/bin/env python3
"""Solve the variable-coefficient Helmholtz MMS on a GLL mesh bundle."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from spectrax.solver.multiblock import (
    LocalBlock,
    MultiBlockSystem,
    apply_global,
    global_diagonal,
    make_block_jacobi,
    plot_result,
    solve_multiblock,
)
from spectrax.solver.basis import gll_rule
from spectrax.solver.lor import make_lor_amg_preconditioner
from spectrax.solver.operator import assemble_rhs, make_sem_operator
from spectrax.solver.p_multigrid import (
    make_block_pmg_preconditioner,
    make_global_multilevel_pmg_preconditioner,
    make_global_two_level_pmg_preconditioner,
)
from spectrax.solver.single_mms import coefficients_and_rhs, manufactured_solution
from spectrax.solver.types import SemBlock

_cache_root = Path(os.environ.get("PACCX_MPL_CACHE", tempfile.gettempdir())) / "paccx_mpl_cache"
(_cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
(_cache_root / "xdg").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))


def natural_face_key(face: str) -> tuple[str, int]:
    prefix = "".join(ch for ch in face if not ch.isdigit())
    suffix = "".join(ch for ch in face if ch.isdigit())
    return prefix, int(suffix or 0)


def parse_pmg_levels(value: str | None) -> list[int] | None:
    if value is None:
        return None
    levels = [int(item) for item in value.split(",") if item]
    if len(levels) < 2:
        raise argparse.ArgumentTypeError("--pmg-levels needs at least two comma-separated orders")
    return levels


def coordinate_key(x: float, y: float, tolerance: float) -> tuple[int, int]:
    return int(round(x / tolerance)), int(round(y / tolerance))


def edge_key(points: np.ndarray, tolerance: float) -> tuple[tuple[int, int], ...]:
    keys = np.rint(np.asarray(points, dtype=float) / tolerance).astype(np.int64)
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    return tuple(map(tuple, keys[order]))


def sem_block_from_xy(x: np.ndarray, y: np.ndarray) -> SemBlock:
    order = x.shape[0] - 1
    rule = gll_rule(order)
    x_xi = rule.d @ x
    y_xi = rule.d @ y
    x_eta = x @ rule.d.T
    y_eta = y @ rule.d.T
    jac = x_xi * y_eta - x_eta * y_xi
    abs_jac = np.abs(jac)
    if float(np.min(abs_jac)) <= 1.0e-13:
        raise RuntimeError(f"near-singular GLL block: min |J|={float(np.min(abs_jac)):.3e}")
    return SemBlock(
        x=x,
        y=y,
        jacobian=abs_jac,
        g11=(x_eta * x_eta + y_eta * y_eta) / abs_jac,
        g12=-(x_xi * x_eta + y_xi * y_eta) / abs_jac,
        g22=(x_xi * x_xi + y_xi * y_xi) / abs_jac,
        weights2d=np.outer(rule.w, rule.w),
        d=rule.d,
    )


def block_edges(x: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    return [
        np.column_stack([x[:, 0], y[:, 0]]),
        np.column_stack([x[-1, :], y[-1, :]]),
        np.column_stack([x[:, -1], y[:, -1]]),
        np.column_stack([x[0, :], y[0, :]]),
    ]


def edge_node_indices(edge_position: int, order: int) -> tuple[np.ndarray, np.ndarray]:
    p = order
    idx = np.arange(p + 1, dtype=np.int64)
    if edge_position == 0:
        return idx, np.zeros_like(idx)
    if edge_position == 1:
        return np.full_like(idx, p), idx
    if edge_position == 2:
        return idx, np.full_like(idx, p)
    if edge_position == 3:
        return np.zeros_like(idx), idx
    raise ValueError(edge_position)


def merge_block_nodes(blocks: list[SemBlock], tolerance: float) -> tuple[list[np.ndarray], np.ndarray]:
    sizes = [block.x.size for block in blocks]
    coords = np.concatenate(
        [np.column_stack((block.x.ravel(), block.y.ravel())) for block in blocks],
        axis=0,
    )
    keys = np.rint(coords / tolerance).astype(np.int64)
    _, first_indices, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    global_points = coords[first_indices]
    offsets = np.cumsum([0, *sizes])
    local_maps = [
        inverse[offsets[index] : offsets[index + 1]].reshape(blocks[index].x.shape)
        for index in range(len(blocks))
    ]
    return local_maps, global_points


def build_system(
    mesh_path: Path,
    *,
    quadrature_order: int,
    merge_tolerance: float,
    face_ids: list[str] | None = None,
) -> MultiBlockSystem:
    provisional: list[tuple[str, SemBlock]] = []
    with h5py.File(mesh_path, "r") as h5:
        selected_faces = sorted(face_ids if face_ids is not None else h5["faces"].keys(), key=natural_face_key)
        for face_id in selected_faces:
            group = h5[f"faces/{face_id}"]
            block = sem_block_from_xy(np.asarray(group["x"], dtype=float), np.asarray(group["y"], dtype=float))
            provisional.append((face_id, block))

    edge_owners: dict[tuple[tuple[int, int], ...], list[tuple[int, int]]] = {}
    for block_index, (_, block) in enumerate(provisional):
        for edge_position, edge in enumerate(block_edges(block.x, block.y)):
            edge_owners.setdefault(edge_key(edge, merge_tolerance), []).append((block_index, edge_position))

    exterior_masks = [np.zeros(block.x.shape, dtype=bool) for _, block in provisional]
    for owners in edge_owners.values():
        if len(owners) == 1:
            block_index, edge_position = owners[0]
            order = provisional[block_index][1].x.shape[0] - 1
            ii, jj = edge_node_indices(edge_position, order)
            exterior_masks[block_index][ii, jj] = True
        elif len(owners) != 2:
            raise RuntimeError(f"nonmanifold edge with {len(owners)} owners")

    local_maps, global_xy = merge_block_nodes([block for _, block in provisional], merge_tolerance)

    n_global = global_xy.shape[0]
    boundary_mask = np.zeros(n_global, dtype=bool)
    rhs_indices = []
    rhs_values = []
    exact_indices = []
    exact_values = []
    boundary_indices = []
    blocks: list[LocalBlock] = []
    for (face_id, block), exterior, local_to_global in zip(provisional, exterior_masks, local_maps):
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
                face_id=face_id,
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


def write_output(path: Path, system: MultiBlockSystem, result: dict, args: argparse.Namespace) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "spectrax.gll_mesh_mms.v1"
        h5.attrs["mesh"] = str(args.mesh)
        h5.attrs["quadrature_order"] = int(args.quadrature_order)
        h5.attrs["preconditioner"] = result["preconditioner"]
        h5.attrs["solver"] = result["solver"]
        h5.attrs["rel_l2"] = float(result["rel_l2"])
        h5.attrs["max_abs_error"] = float(result["max_abs_error"])
        h5.attrs["iterations"] = int(result["iterations"])
        h5.attrs["final_residual"] = float(result["final_residual"])
        if "final_relative_residual" in result:
            h5.attrs["final_relative_residual"] = float(result["final_relative_residual"])
        for key, value in result.get("preconditioner_metadata", {}).items():
            h5.attrs[f"preconditioner_{key}"] = int(value)
        h5.create_dataset("global_x", data=system.global_x)
        h5.create_dataset("global_y", data=system.global_y)
        h5.create_dataset("boundary_mask", data=system.boundary_mask.astype(np.int8))
        h5.create_dataset("exact_global", data=system.exact_global)
        h5.create_dataset("numerical_global", data=result["numerical"])
        h5.create_dataset("error_global", data=result["error_global"])
        h5.create_dataset("residual_history", data=result["residual_history"])
        blocks_group = h5.create_group("blocks")
        for local, local_result in zip(system.blocks, result["local_results"]):
            group = blocks_group.create_group(local.face_id)
            group.create_dataset("x", data=local.block.x)
            group.create_dataset("y", data=local.block.y)
            group.create_dataset("local_to_global", data=local.local_to_global)
            group.create_dataset("exterior_mask", data=local.exterior_mask.astype(np.int8))
            group.create_dataset("numerical", data=local_result["numerical"])
            group.create_dataset("error", data=local_result["error"])


def collect_solution(system: MultiBlockSystem, numerical: np.ndarray, residual_history: list[float], *, solver: str, preconditioner: str) -> dict:
    error = numerical - system.exact_global
    l2_error = 0.0
    l2_exact = 0.0
    local_results = []
    for local in system.blocks:
        values = numerical[local.local_to_global.ravel()].reshape(local.block.x.shape)
        exact = local.exact_values
        local_error = values - exact
        values_q = local.operator.interp @ values @ local.operator.interp.T
        exact_q, _, _, _ = manufactured_solution(local.operator.x, local.operator.y)
        error_q = values_q - exact_q
        weight = local.operator.weights2d * local.operator.jacobian
        l2_error += float(np.sum(weight * error_q * error_q))
        l2_exact += float(np.sum(weight * exact_q * exact_q))
        local_results.append({"face_id": local.face_id, "numerical": values, "error": local_error})
    return {
        "solver": solver,
        "preconditioner": preconditioner,
        "numerical": numerical,
        "error_global": error,
        "local_results": local_results,
        "residual_history": np.asarray(residual_history, dtype=float),
        "rel_l2": math.sqrt(l2_error / l2_exact),
        "max_abs_error": float(max(np.max(np.abs(item["error"])) for item in local_results)),
        "iterations": len(residual_history),
        "final_residual": residual_history[-1] if residual_history else float("nan"),
    }


def solve_gmres(
    system: MultiBlockSystem,
    preconditioner: str,
    rtol: float,
    maxiter: int,
    restart: int,
    *,
    pmg_coarse_order: int = 6,
    pmg_smoother_sweeps: int = 4,
    pmg_smoother_omega: float = 0.75,
    pmg_coarse_solver: str = "sparse-direct",
    pmg_coarse_rtol: float = 1.0e-10,
    pmg_coarse_maxiter: int | None = None,
    pmg_levels: list[int] | None = None,
) -> dict:
    boundary_values = np.zeros_like(system.exact_global)
    boundary_values[system.boundary_mask] = system.exact_global[system.boundary_mask]
    rhs = system.rhs_global - apply_global(system, boundary_values)
    rhs_free = rhs[system.free_ids]

    def matvec(free_values: np.ndarray) -> np.ndarray:
        full = np.zeros_like(system.exact_global)
        full[system.free_ids] = free_values
        return apply_global(system, full)[system.free_ids]

    op = LinearOperator((system.free_ids.size, system.free_ids.size), matvec=matvec, dtype=float)
    preconditioner_metadata: dict[str, int] = {}
    if preconditioner == "none":
        precond = None
    elif preconditioner == "jacobi":
        diag = global_diagonal(system)[system.free_ids]
        if np.any(diag <= 0.0):
            raise RuntimeError(f"nonpositive Jacobi diagonal: {float(np.min(diag)):.3e}")
        inv_diag = 1.0 / diag
        precond = LinearOperator(op.shape, matvec=lambda values: inv_diag * values, dtype=float)
    elif preconditioner == "block-jacobi":
        precond = make_block_jacobi(system)
    elif preconditioner == "block-pmg":
        precond = make_block_pmg_preconditioner(system)
    elif preconditioner == "global-pmg":
        if pmg_levels is None:
            precond, preconditioner_metadata = make_global_two_level_pmg_preconditioner(
                system,
                coarse_order=pmg_coarse_order,
                smoother_sweeps=pmg_smoother_sweeps,
                smoother_omega=pmg_smoother_omega,
                coarse_solver=pmg_coarse_solver,
                coarse_rtol=pmg_coarse_rtol,
                coarse_maxiter=pmg_coarse_maxiter,
            )
        else:
            precond, preconditioner_metadata = make_global_multilevel_pmg_preconditioner(
                system,
                orders=pmg_levels,
                smoother_sweeps=pmg_smoother_sweeps,
                smoother_omega=pmg_smoother_omega,
            )
    elif preconditioner == "lor-amg":
        precond = make_lor_amg_preconditioner(system)
    else:
        raise ValueError(preconditioner)

    residual_history: list[float] = []
    solution, info = gmres(
        op,
        rhs_free,
        M=precond,
        rtol=rtol,
        atol=0.0,
        restart=restart,
        maxiter=maxiter,
        callback=lambda residual: residual_history.append(float(residual)),
        callback_type="pr_norm",
    )
    if info != 0:
        raise RuntimeError(f"GMRES failed with info={info}, last residual={residual_history[-1] if residual_history else float('nan'):.3e}")
    numerical = boundary_values.copy()
    numerical[system.free_ids] = solution
    result = collect_solution(system, numerical, residual_history, solver="gmres", preconditioner=preconditioner)
    result["preconditioner_metadata"] = preconditioner_metadata
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--quadrature-order", type=int, default=16)
    parser.add_argument("--solver", choices=("cg", "bicgstab", "gmres"), default="gmres")
    parser.add_argument("--preconditioner", choices=("none", "jacobi", "block-jacobi", "block-pmg", "global-pmg", "lor-amg"), default="block-jacobi")
    parser.add_argument("--faces", nargs="+", help="Optional subset of face ids to solve as a Dirichlet subdomain.")
    parser.add_argument("--pmg-coarse-order", type=int, default=6)
    parser.add_argument("--pmg-smoother-sweeps", type=int, default=4)
    parser.add_argument("--pmg-smoother-omega", type=float, default=0.75)
    parser.add_argument("--pmg-coarse-solver", choices=("sparse-direct", "sparse-cg", "matrix-free-cg"), default="sparse-direct")
    parser.add_argument("--pmg-coarse-rtol", type=float, default=1.0e-10)
    parser.add_argument("--pmg-coarse-maxiter", type=int)
    parser.add_argument("--pmg-levels", type=parse_pmg_levels, help="Comma-separated multilevel pMG orders, e.g. 12,6,2.")
    parser.add_argument("--rtol", type=float, default=1.0e-10)
    parser.add_argument("--maxiter", type=int, default=800)
    parser.add_argument("--restart", type=int, default=80)
    parser.add_argument("--merge-tolerance", type=float, default=1.0e-10)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--plot", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = args.output or args.mesh.with_name(args.mesh.stem + "_mms.h5")
    plot = args.plot or args.mesh.with_name(args.mesh.stem + "_mms.png")
    system = build_system(args.mesh, quadrature_order=args.quadrature_order, merge_tolerance=args.merge_tolerance, face_ids=args.faces)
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
    write_output(output, system, result, args)
    plot_result(plot, system, result)
    print(json.dumps({
        "output": str(output),
        "plot": str(plot),
        "blocks": len(system.blocks),
        "global_nodes": int(system.exact_global.size),
        "free_nodes": int(system.free_ids.size),
        "boundary_nodes": int(np.sum(system.boundary_mask)),
        "rel_l2": result["rel_l2"],
        "max_abs_error": result["max_abs_error"],
        "iterations": result["iterations"],
        "final_residual": result["final_residual"],
        "final_relative_residual": result.get("final_relative_residual"),
        "solver": result["solver"],
        "preconditioner": result["preconditioner"],
        "quadrature_order": args.quadrature_order,
        "preconditioner_metadata": result.get("preconditioner_metadata", {}),
    }, indent=2))


if __name__ == "__main__":
    main()
