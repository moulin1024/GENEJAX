#!/usr/bin/env python
"""Compare compressed JAX GMG and PyAMG on a cut-cell annulus weighted Poisson problem."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=256, help="background square interior resolution")
    parser.add_argument("--levels", type=int, default=5)
    parser.add_argument("--inner-radius", type=float, default=0.22)
    parser.add_argument("--outer-radius", type=float, default=0.45)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--weight-amplitude", type=float, default=0.5)
    parser.add_argument("--rtol", type=float, default=1.0e-8)
    parser.add_argument("--atol", type=float, default=1.0e-12)
    parser.add_argument("--maxiter", type=int, default=200)
    parser.add_argument("--presweeps", type=int, default=2)
    parser.add_argument("--postsweeps", type=int, default=2)
    parser.add_argument("--coarse-sweeps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-pyamg", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    build_t0 = time.perf_counter()
    host_levels = build_annulus_hierarchy(args)
    from genejax.workflows.jax_runtime.field_cache import _attach_structured_gmg_metadata, _jaxify_gmg_hierarchy

    _attach_structured_gmg_metadata(host_levels)
    levels = _jaxify_gmg_hierarchy(tuple(host_levels), jnp)
    static = make_static(levels, args, jnp)
    operators = build_jax_operators(host_levels, levels, static, args, jnp)
    level_operators = tuple({"coeffs": op["coeffs"][None, ...], "diag": op["diag"][None, ...]} for op in operators)
    exact = jnp.asarray(manufactured_exact(host_levels[0], args), dtype=jnp.float64)[None, :]
    from genejax.numerics.gmg_linear_solves.jax import _field_matvec_matrix_free_batched

    rhs = _field_matvec_matrix_free_batched(level_operators[0]["coeffs"], exact, static)
    build_s = time.perf_counter() - build_t0

    results: dict[str, Any] = {}
    results["jax_compressed"] = run_jax_compressed(level_operators, rhs, exact, levels, static, args, jax, jnp)
    if not args.skip_pyamg:
        results["pyamg"] = run_pyamg(host_levels[0], args)

    summary = {
        "schema": "genejax.prototype.annulus_weighted_poisson_compare.v1",
        "n": int(args.n),
        "levels": int(args.levels),
        "inner_radius": float(args.inner_radius),
        "outer_radius": float(args.outer_radius),
        "alpha": float(args.alpha),
        "weight_amplitude": float(args.weight_amplitude),
        "rtol": float(args.rtol),
        "atol": float(args.atol),
        "maxiter": int(args.maxiter),
        "presweeps": int(args.presweeps),
        "postsweeps": int(args.postsweeps),
        "coarse_sweeps": int(args.coarse_sweeps),
        "build_s": float(build_s),
        "level_active_points": [int(level["n_points"]) for level in host_levels],
        "level_inner_points": [int(level["inner0"].shape[0]) for level in host_levels],
        "level_tile_shapes": [
            [int(level["structured"]["shape_i"]), int(level["structured"]["shape_j"])]
            for level in levels
        ],
        "results": results,
    }
    print(json.dumps(json_safe(summary), indent=2, sort_keys=True), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(json_safe(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[annulus] wrote {args.output}", flush=True)
    return 0


def build_annulus_hierarchy(args: argparse.Namespace) -> list[dict[str, object]]:
    n = int(args.n)
    h0 = 1.0 / float(n + 1)
    cart_i, cart_j, pinfo = finest_annulus_points(n=n, inner_radius=float(args.inner_radius), outer_radius=float(args.outer_radius))
    levels = []
    for level_index in range(int(args.levels)):
        pinfo = complete_inner_stencils(cart_i, cart_j, pinfo)
        levels.append(make_host_level(cart_i, cart_j, pinfo, spacing=h0 * float(2**level_index), level_index=level_index))
        if level_index == int(args.levels) - 1:
            break
        transfer = coarsen_geometry(cart_i, cart_j, pinfo)
        fine = levels[-1]
        cart_i = transfer["coarse_cart_i"]
        cart_j = transfer["coarse_cart_j"]
        pinfo = complete_inner_stencils(cart_i, cart_j, transfer["coarse_pinfo"])
        fine_to_coarse = transfer["fine_to_coarse"]
        fine["fine_to_coarse"] = fine_to_coarse
        counts = np.bincount(fine_to_coarse, minlength=int(cart_i.size)).astype(np.float64)
        fine["restriction_weights"] = (1.0 / counts[fine_to_coarse]).astype(np.float64)
        fine["coarse_n_points"] = int(cart_i.size)
        attach_inner_restriction(fine, pinfo, fine_to_coarse)
    return levels


def finest_annulus_points(*, n: int, inner_radius: float, outer_radius: float):
    h = 1.0 / float(n + 1)
    grid_i, grid_j = np.meshgrid(np.arange(1, n + 2, dtype=np.int32), np.arange(1, n + 2, dtype=np.int32), indexing="ij")
    x = grid_i.astype(np.float64) * h
    y = grid_j.astype(np.float64) * h
    r = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
    active = (r >= float(inner_radius)) & (r <= float(outer_radius))
    active &= (grid_i > 1) & (grid_i < n + 1) & (grid_j > 1) & (grid_j < n + 1)
    cart_i = grid_i[active].astype(np.int32)
    cart_j = grid_j[active].astype(np.int32)
    active_set = {(int(i), int(j)) for i, j in zip(cart_i, cart_j, strict=True)}
    pinfo = np.empty((cart_i.size,), dtype=np.int32)
    for index, (i, j) in enumerate(zip(cart_i, cart_j, strict=True)):
        neighbors = ((int(i) - 1, int(j)), (int(i) + 1, int(j)), (int(i), int(j) - 1), (int(i), int(j) + 1))
        pinfo[index] = 1 if all(neighbor in active_set for neighbor in neighbors) else 2
    return cart_i, cart_j, pinfo


def complete_inner_stencils(cart_i: np.ndarray, cart_j: np.ndarray, pinfo: np.ndarray) -> np.ndarray:
    out = np.asarray(pinfo, dtype=np.int32).copy()
    active_set = {(int(i), int(j)) for i, j in zip(cart_i, cart_j, strict=True)}
    changed = True
    while changed:
        changed = False
        for index, (i, j) in enumerate(zip(cart_i, cart_j, strict=True)):
            if int(out[index]) != 1:
                continue
            neighbors = ((int(i) - 1, int(j)), (int(i) + 1, int(j)), (int(i), int(j) - 1), (int(i), int(j) + 1))
            if not all(neighbor in active_set for neighbor in neighbors):
                out[index] = 2
                changed = True
    return out


def make_host_level(cart_i: np.ndarray, cart_j: np.ndarray, pinfo: np.ndarray, *, spacing: float, level_index: int):
    from genejax.workflows.jax_runtime.field_cache import _field_equation_stencil_from_cells

    inner0 = np.flatnonzero(pinfo == 1).astype(np.int32)
    boundary0 = np.flatnonzero(pinfo == 2).astype(np.int32)
    return {
        "level": level_index + 1,
        "n_points": int(cart_i.size),
        "n_boundary": int(boundary0.size),
        "spacing": np.asarray(float(spacing), dtype=np.float64),
        "cart_i": np.asarray(cart_i, dtype=np.int32),
        "cart_j": np.asarray(cart_j, dtype=np.int32),
        "pinfo": np.asarray(pinfo, dtype=np.int32),
        "inner0": inner0,
        "fes": _field_equation_stencil_from_cells(cart_i, cart_j, pinfo),
        "boundary0": boundary0,
        "ghost0": np.asarray([], dtype=np.int32),
        "boundary_types": np.zeros((boundary0.size,), dtype=np.int32),
        "boundary_upstream0": np.zeros((boundary0.size,), dtype=np.int32),
        "boundary_upstream1": np.zeros((boundary0.size,), dtype=np.int32),
        "boundary_has_upstream1": np.zeros((boundary0.size,), dtype=bool),
    }


def coarsen_geometry(cart_i: np.ndarray, cart_j: np.ndarray, pinfo: np.ndarray) -> dict[str, np.ndarray]:
    coarse_i = np.floor_divide(cart_i - int(cart_i.min()), 2).astype(np.int32)
    coarse_j = np.floor_divide(cart_j - int(cart_j.min()), 2).astype(np.int32)
    cells = np.stack([coarse_i, coarse_j], axis=1)
    unique_cells, fine_to_coarse = np.unique(cells, axis=0, return_inverse=True)
    has_boundary = np.bincount(fine_to_coarse, weights=(pinfo == 2), minlength=unique_cells.shape[0]) > 0
    has_inner = np.bincount(fine_to_coarse, weights=(pinfo == 1), minlength=unique_cells.shape[0]) > 0
    coarse_pinfo = np.where(has_boundary, 2, np.where(has_inner, 1, 2)).astype(np.int32)
    return {
        "fine_to_coarse": fine_to_coarse.astype(np.int32),
        "coarse_cart_i": (unique_cells[:, 0] + 1).astype(np.int32),
        "coarse_cart_j": (unique_cells[:, 1] + 1).astype(np.int32),
        "coarse_pinfo": coarse_pinfo,
    }


def attach_inner_restriction(fine: dict[str, object], coarse_pinfo: np.ndarray, fine_to_coarse: np.ndarray) -> None:
    fine_pinfo = np.asarray(fine["pinfo"], dtype=np.int32)
    fine_inner0 = np.flatnonzero(fine_pinfo == 1).astype(np.int32)
    fine_inner_rank = np.full((int(fine["n_points"]),), -1, dtype=np.int32)
    fine_inner_rank[fine_inner0] = np.arange(fine_inner0.size, dtype=np.int32)
    coarse_inner0 = np.flatnonzero(coarse_pinfo == 1).astype(np.int32)
    coarse_inner_rank = np.full((coarse_pinfo.size,), -1, dtype=np.int32)
    coarse_inner_rank[coarse_inner0] = np.arange(coarse_inner0.size, dtype=np.int32)
    mapped = fine_to_coarse[fine_inner0]
    keep = coarse_inner_rank[mapped] >= 0
    counts = np.bincount(mapped[keep], minlength=coarse_pinfo.size).astype(np.float64)
    fine["inner_restriction_fine0"] = fine_inner_rank[fine_inner0[keep]].astype(np.int32)
    fine["inner_restriction_coarse0"] = coarse_inner_rank[mapped[keep]].astype(np.int32)
    fine["inner_restriction_weights"] = (1.0 / counts[mapped[keep]]).astype(np.float64)


def build_jax_operators(host_levels, levels, static, args, jnp):
    from genejax.numerics.gmg_linear_solves import build_operator_hierarchy_from_components

    co_levels = tuple(jnp.asarray(coefficient_values(level, args), dtype=jnp.float64) for level in host_levels)
    xi_levels = tuple(jnp.ones((int(level["inner0"].shape[0]),), dtype=jnp.float64) for level in levels)
    lambda_levels = tuple(jnp.full((int(level["inner0"].shape[0]),), float(args.alpha), dtype=jnp.float64) for level in levels)
    return build_operator_hierarchy_from_components(co_levels, xi_levels, lambda_levels, static)


def make_static(levels, args, jnp):
    finest = levels[0]
    return SimpleNamespace(
        field_solver_arrays={
            "gmg_hierarchy": levels,
            "gmg_n_levels": len(levels),
            "gmg_presweeps": int(args.presweeps),
            "gmg_postsweeps": int(args.postsweeps),
            "gmg_coarsest_sweeps": int(args.coarse_sweeps),
            "n_points": int(finest["n_points"]),
            "spacing_f": finest["spacing"],
            "fes": finest["fes"],
            "inner0": finest["inner0"],
            "boundary0": finest["boundary0"],
            "boundary_rhs": jnp.zeros((int(finest["boundary0"].shape[0]),), dtype=jnp.float64),
            "ghost0": finest["ghost0"],
            "indices": jnp.asarray([], dtype=jnp.int32),
            "ghost_positions": jnp.asarray([], dtype=jnp.int32),
        }
    )


def coefficient_values(level: dict[str, object], args) -> np.ndarray:
    cart_i = np.asarray(level["cart_i"], dtype=np.float64)
    cart_j = np.asarray(level["cart_j"], dtype=np.float64)
    h = float(level["spacing"])
    x = cart_i * h
    y = cart_j * h
    return 1.0 + float(args.weight_amplitude) * np.sin(2.0 * math.pi * x) * np.sin(2.0 * math.pi * y)


def manufactured_exact(level: dict[str, object], args) -> np.ndarray:
    cart_i = np.asarray(level["cart_i"], dtype=np.float64)
    cart_j = np.asarray(level["cart_j"], dtype=np.float64)
    h = float(level["spacing"])
    x = cart_i * h
    y = cart_j * h
    r = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
    theta = np.arctan2(y - 0.5, x - 0.5)
    radial = (r - float(args.inner_radius)) / (float(args.outer_radius) - float(args.inner_radius))
    values = np.sin(math.pi * radial) * (1.0 + 0.25 * np.cos(2.0 * theta))
    return values.astype(np.float64)


def run_jax_compressed(level_operators, rhs, exact, levels, static, args, jax, jnp):
    from genejax.numerics.gmg_linear_solves.jax import solve_field_operator_gmg_batched

    x0 = jnp.zeros_like(exact).at[:, levels[0]["boundary0"]].set(
        exact[:, levels[0]["boundary0"]],
        unique_indices=True,
    )

    def solve_once(rhs_arg, x0_arg):
        return solve_field_operator_gmg_batched(
            level_operators[0]["coeffs"],
            rhs_arg,
            level_operators[0]["diag"],
            static,
            level_operators=level_operators,
            x0=x0_arg,
            tol=float(args.rtol),
            atol=float(args.atol),
            maxiter=int(args.maxiter),
            gmg_presweeps=int(args.presweeps),
            gmg_postsweeps=int(args.postsweeps),
            gmg_coarsest_sweeps=int(args.coarse_sweeps),
        )

    solve_fn = jax.jit(solve_once)
    return run_jax_repeats(solve_fn, rhs, x0, exact, levels[0], args, jax)


def run_jax_repeats(solve_fn, rhs, x0, exact, finest_level, args, jax):
    warmup_times = []
    for _ in range(max(0, int(args.warmup))):
        elapsed, value = timed(lambda: solve_fn(rhs, x0), jax)
        warmup_times.append(elapsed)
    repeats = []
    for repeat in range(max(1, int(args.repeats))):
        elapsed, (solution, diagnostics) = timed(lambda: solve_fn(rhs, x0), jax)
        solution_inner = solution[:, finest_level["inner0"]]
        exact_inner = exact[:, finest_level["inner0"]]
        relerr = np.linalg.norm(np.asarray(solution_inner - exact_inner)) / max(
            np.linalg.norm(np.asarray(exact_inner)),
            np.finfo(float).tiny,
        )
        repeats.append(
            {
                "repeat": repeat + 1,
                "elapsed_s": float(elapsed),
                "iterations": int(np.asarray(diagnostics["iterations"])),
                "max_relative_residual": float(np.asarray(diagnostics["max_relative_residual"])),
                "max_residual_norm": float(np.asarray(diagnostics["max_residual_norm"])),
                "relative_l2_error": float(relerr),
            }
        )
    return {"warmup_times_s": warmup_times, "repeats": repeats, "timing_s": summarize_repeat_timing(repeats)}


def run_pyamg(finest: dict[str, object], args):
    import pyamg

    t0 = time.perf_counter()
    matrix, rhs, exact_inner = assemble_inner_matrix(finest, args)
    assembly_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    ml = pyamg.smoothed_aggregation_solver(matrix, symmetry="symmetric")
    preconditioner = ml.aspreconditioner(cycle="V")
    setup_s = time.perf_counter() - t0
    for _ in range(max(0, int(args.warmup))):
        solve_pyamg_once(pyamg, matrix, rhs, preconditioner, args)
    repeats = []
    for repeat in range(max(1, int(args.repeats))):
        elapsed, solution, residuals, info = solve_pyamg_once(pyamg, matrix, rhs, preconditioner, args)
        residual = np.linalg.norm(matrix @ solution - rhs)
        relres = residual / max(np.linalg.norm(rhs), np.finfo(float).tiny)
        relerr = np.linalg.norm(solution - exact_inner) / max(np.linalg.norm(exact_inner), np.finfo(float).tiny)
        repeats.append(
            {
                "repeat": repeat + 1,
                "elapsed_s": float(elapsed),
                "iterations": max(0, len(residuals) - 1),
                "info": int(info),
                "max_relative_residual": float(relres),
                "max_residual_norm": float(residual),
                "relative_l2_error": float(relerr),
            }
        )
    return {
        "assembly_s": float(assembly_s),
        "setup_s": float(setup_s),
        "matrix_n": int(matrix.shape[0]),
        "matrix_nnz": int(matrix.nnz),
        "levels": len(ml.levels),
        "level_sizes": [int(level.A.shape[0]) for level in ml.levels],
        "repeats": repeats,
        "timing_s": summarize_repeat_timing(repeats),
    }


def assemble_inner_matrix(finest: dict[str, object], args):
    from scipy import sparse

    pinfo = np.asarray(finest["pinfo"], dtype=np.int32)
    inner0 = np.asarray(finest["inner0"], dtype=np.int32)
    inner_rank = np.full((int(finest["n_points"]),), -1, dtype=np.int32)
    inner_rank[inner0] = np.arange(inner0.size, dtype=np.int32)
    co = coefficient_values(finest, args)
    exact = manufactured_exact(finest, args)
    fes = np.asarray(finest["fes"], dtype=np.int32) - 1
    two_h2_inv = 1.0 / (2.0 * float(finest["spacing"]) * float(finest["spacing"]))
    rows = []
    cols = []
    vals = []
    rhs = np.zeros((inner0.size,), dtype=np.float64)
    for row_index, stencil in enumerate(fes):
        center = int(stencil[4])
        co_center = co[center]
        coeffs = np.asarray(
            [
                -two_h2_inv * (co[int(stencil[0])] + co_center),
                -two_h2_inv * (co[int(stencil[1])] + co_center),
                -two_h2_inv * (co[int(stencil[2])] + co_center),
                -two_h2_inv * (co[int(stencil[3])] + co_center),
                two_h2_inv * (
                    co[int(stencil[0])]
                    + co[int(stencil[1])]
                    + co[int(stencil[2])]
                    + co[int(stencil[3])]
                    + 4.0 * co_center
                )
                + float(args.alpha),
            ],
            dtype=np.float64,
        )
        for coeff, point in zip(coeffs[:4], stencil[:4], strict=True):
            rank = int(inner_rank[int(point)])
            if rank >= 0:
                rows.append(row_index)
                cols.append(rank)
                vals.append(float(coeff))
            else:
                rhs[row_index] -= float(coeff) * exact[int(point)]
        rows.append(row_index)
        cols.append(row_index)
        vals.append(float(coeffs[4]))
        rhs[row_index] += float(np.dot(coeffs, exact[stencil]))
    matrix = sparse.csr_matrix((vals, (rows, cols)), shape=(inner0.size, inner0.size))
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix, rhs, exact[inner0]


def solve_pyamg_once(pyamg, matrix, rhs, preconditioner, args):
    residuals: list[float] = []
    t0 = time.perf_counter()
    solution, info = pyamg.krylov.cg(
        matrix,
        rhs,
        tol=float(args.rtol),
        maxiter=int(args.maxiter),
        M=preconditioner,
        residuals=residuals,
    )
    return time.perf_counter() - t0, np.asarray(solution, dtype=np.float64), residuals, int(info)


def timed(fn, jax_module):
    start = time.perf_counter()
    value = fn()
    jax_module.block_until_ready(value)
    return time.perf_counter() - start, value


def summarize_repeat_timing(repeats: list[dict[str, Any]]) -> dict[str, float]:
    times = [float(item["elapsed_s"]) for item in repeats]
    return {
        "mean_s": float(np.mean(times)) if times else 0.0,
        "median_s": float(np.median(times)) if times else 0.0,
        "min_s": float(np.min(times)) if times else 0.0,
        "max_s": float(np.max(times)) if times else 0.0,
    }


def json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())
