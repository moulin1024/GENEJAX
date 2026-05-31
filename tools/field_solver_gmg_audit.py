#!/usr/bin/env python
"""Audit one JAX field equation solve: direct reference vs matrix-free GMG."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from genejax.jax.field_assembly import (  # noqa: E402
    solve_assembled_direct_arrays,
)
from genejax.jax.operators import (  # noqa: E402
    collision_moments,
    coulomb_logarithm,
    field_inputs,
)
from genejax.jax.stage import (  # noqa: E402
    compute_ohm_buffers,
    compute_pre_dynamic_rhs,
    field_operator_hierarchies_for_stage,
    field_systems_for_stage,
    ohm_operator_hierarchy_for_stage,
    ohm_system_for_stage,
)
from genejax.numerics.gmg_linear_solves import (  # noqa: E402
    field_operator_residual,
    solve_field_operator_gmg,
    solve_field_operator_gmg_structured_batched,
    structured_field_operator_residual_batched,
)
from genejax.workflows.jax_runtime import build_jax_static_context, initialize_jax_state  # noqa: E402
from genejax.workflows.context import build_static_context_from_ref  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("data/audit_ref/default/params_in.txt"))
    parser.add_argument("--mesh", type=Path, default=Path("data/audit_ref/generated/mesh_jax.nc"))
    parser.add_argument("--equilibrium", type=Path, default=Path("data/audit_ref/default/TCV-X21.nc"))
    parser.add_argument("--equation", choices=("quasineutrality", "ampere", "ohm"), default="quasineutrality")
    parser.add_argument(
        "--solver",
        choices=("jax_gmg", "jax_gmg_structured"),
        default="jax_gmg_structured",
    )
    parser.add_argument(
        "--compare-solver",
        choices=("jax_gmg", "jax_gmg_structured"),
        default=None,
        help="Optional second solver timed on the same assembled equation for direct performance comparison.",
    )
    parser.add_argument("--phi-index", type=int, default=0)
    parser.add_argument("--n-levels", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=15)
    parser.add_argument("--solver-tol", type=float, default=1.0e-10)
    parser.add_argument("--solver-atol", type=float, default=1.0e-12)
    parser.add_argument("--preconditioner-precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup solves excluded from timing.")
    parser.add_argument("--repeats", type=int, default=5, help="Timed solves used for mean/min timing.")
    parser.add_argument("--atol-solution", type=float, default=1.0e-8)
    parser.add_argument("--atol-residual", type=float, default=1.0e-8)
    parser.add_argument("--output", type=Path, default=Path("data/audit_ref/reports/field_solver_gmg_audit.json"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    host_context = build_static_context_from_ref(
        params_path=args.params,
        mesh_path=args.mesh,
        equilibrium_path=args.equilibrium,
    )
    if int(args.n_levels) < 1:
        raise ValueError("--n-levels must be >= 1")
    host_context = replace(
        host_context,
        run=replace(host_context.run, mesh=replace(host_context.run.mesh, n_levels=int(args.n_levels))),
    )
    static = build_jax_static_context(host_context, n_phi=int(host_context.run.mesh.n_points_phi))
    state = initialize_jax_state(host_context, static)
    inputs = field_inputs(state.f, static)

    phi_index = int(args.phi_index)
    if not (0 <= phi_index < int(static.n_phi)):
        raise ValueError(f"--phi-index must be in [0, {int(static.n_phi)})")

    if args.equation == "quasineutrality":
        qn_data, qn_rhs, _, _ = field_systems_for_stage(inputs, static, phi_index)
        (
            qn_h_coeffs,
            qn_h_rhs,
            qn_h_diag,
            qn_levels,
            *_,
        ) = field_operator_hierarchies_for_stage(inputs, static, phi_index)
        data, direct_rhs = qn_data, qn_rhs
        coeffs, rhs, diag = qn_h_coeffs, qn_h_rhs, qn_h_diag
        levels = qn_levels
    elif args.equation == "ampere":
        _, _, amp_data, amp_rhs = field_systems_for_stage(inputs, static, phi_index)
        (
            *_,
            amp_h_coeffs,
            amp_h_rhs,
            amp_h_diag,
            amp_levels,
        ) = field_operator_hierarchies_for_stage(inputs, static, phi_index)
        data, direct_rhs = amp_data, amp_rhs
        coeffs, rhs, diag = amp_h_coeffs, amp_h_rhs, amp_h_diag
        levels = amp_levels
    else:
        collog = coulomb_logarithm(collision_moments(state.f, static), static)
        pre_dynamic_df, _ = compute_pre_dynamic_rhs(state, static, collog)
        lambda_ohm, b_ohm, _ = compute_ohm_buffers(state, pre_dynamic_df, static)
        data, direct_rhs = ohm_system_for_stage(lambda_ohm, b_ohm, static, phi_index)
        coeffs, rhs, diag, levels = ohm_operator_hierarchy_for_stage(lambda_ohm, b_ohm, static, phi_index)

    direct_solution, direct_diag = solve_assembled_direct_arrays(data, direct_rhs, static)
    if int(args.n_levels) == 1:
        gmg_solution = direct_solution
        gmg_diag = direct_diag
        effective_solver = "jax_direct_coarsest"
    else:
        gmg_solution, gmg_diag, primary_timing = _time_solver(
            args.solver,
            coeffs,
            rhs,
            diag,
            static,
            levels=levels,
            tol=float(args.solver_tol),
            atol=float(args.solver_atol),
            maxiter=int(args.maxiter),
            preconditioner_precision=str(args.preconditioner_precision),
            warmup=int(args.warmup),
            repeats=int(args.repeats),
        )
        effective_solver = _effective_solver_name(args.solver)
    compare_solution = None
    compare_diag = None
    compare_timing = None
    if int(args.n_levels) > 1 and args.compare_solver is not None:
        compare_solution, compare_diag, compare_timing = _time_solver(
            args.compare_solver,
            coeffs,
            rhs,
            diag,
            static,
            levels=levels,
            tol=float(args.solver_tol),
            atol=float(args.solver_atol),
            maxiter=int(args.maxiter),
            preconditioner_precision=str(args.preconditioner_precision),
            warmup=int(args.warmup),
            repeats=int(args.repeats),
        )

    direct_solution.block_until_ready()
    gmg_solution.block_until_ready()
    if compare_solution is not None:
        compare_solution.block_until_ready()
    diff = gmg_solution - direct_solution
    if args.solver == "jax_gmg_structured":
        gmg_residual = structured_field_operator_residual_batched(
            coeffs[None, ...],
            gmg_solution[None, ...],
            rhs[None, ...],
            static,
            level_operators=None if coeffs.ndim >= 3 else _batch_levels(levels),
        )[0]
    else:
        gmg_residual = field_operator_residual(coeffs, gmg_solution, rhs, static)
    structured_residual = None
    if args.solver == "jax_gmg_structured" and int(args.n_levels) > 1:
        structured_residual = structured_field_operator_residual_batched(
            coeffs[None, ...],
            gmg_solution[None, ...],
            rhs[None, ...],
            static,
            level_operators=None if coeffs.ndim >= 3 else _batch_levels(levels),
        )[0]
    if args.solver == "jax_gmg_structured":
        direct_mf_residual = structured_field_operator_residual_batched(
            coeffs[None, ...],
            direct_solution[None, ...],
            rhs[None, ...],
            static,
            level_operators=None if coeffs.ndim >= 3 else _batch_levels(levels),
        )[0]
    else:
        direct_mf_residual = field_operator_residual(coeffs, direct_solution, rhs, static)
    rhs_norm = jnp.linalg.norm(rhs)
    diff_norm = jnp.linalg.norm(diff)
    direct_norm = jnp.linalg.norm(direct_solution)
    report = {
        "schema": "genejax.field_solver_gmg_audit.v1",
        "equation": args.equation,
        "phi_index": phi_index,
        "n_levels": int(args.n_levels),
        "krylov": "bicgstab",
        "solver": str(args.solver),
        "compare_solver": None if args.compare_solver is None else str(args.compare_solver),
        "maxiter": int(args.maxiter),
        "solver_tol": float(args.solver_tol),
        "solver_atol": float(args.solver_atol),
        "preconditioner_precision": str(args.preconditioner_precision),
        "timing": None if int(args.n_levels) == 1 else primary_timing,
        "effective_solver": effective_solver,
        "n_points": int(static.field_solver_arrays["n_points"]),
        "hierarchy_points": [
            int(level["n_points"]) for level in static.field_solver_arrays["gmg_hierarchy"]
        ],
        "rhs_norm": float(rhs_norm),
        "direct_residual_norm": float(direct_diag.max_residual_norm),
        "direct_relative_residual": float(direct_diag.max_relative_residual),
        "direct_matrix_free_residual_norm": float(jnp.linalg.norm(direct_mf_residual)),
        "gmg_residual_norm": float(_diag_get(gmg_diag, "max_residual_norm")),
        "gmg_relative_residual": float(_diag_get(gmg_diag, "max_relative_residual")),
        "gmg_residual_linf": float(jnp.max(jnp.abs(gmg_residual))),
        "structured_residual_norm": None if structured_residual is None else float(jnp.linalg.norm(structured_residual)),
        "structured_residual_linf": None if structured_residual is None else float(jnp.max(jnp.abs(structured_residual))),
        "solution_l2_error": float(diff_norm),
        "solution_relative_l2_error": float(diff_norm / jnp.maximum(direct_norm, jnp.asarray(1.0e-300, dtype=jnp.float64))),
        "solution_linf_error": float(jnp.max(jnp.abs(diff))),
    }
    if compare_solution is not None:
        compare_diff = gmg_solution - compare_solution
        report["compare"] = {
            "solver": str(args.compare_solver),
            "effective_solver": _effective_solver_name(str(args.compare_solver)),
            "timing": compare_timing,
            "gmg_residual_norm": float(_diag_get(compare_diag, "max_residual_norm")),
            "gmg_relative_residual": float(_diag_get(compare_diag, "max_relative_residual")),
            "solution_l2_delta": float(jnp.linalg.norm(compare_diff)),
            "solution_relative_l2_delta": float(
                jnp.linalg.norm(compare_diff)
                / jnp.maximum(jnp.linalg.norm(compare_solution), jnp.asarray(1.0e-300, dtype=jnp.float64))
            ),
            "solution_linf_delta": float(jnp.max(jnp.abs(compare_diff))),
        }
        primary_mean = float(primary_timing["mean_s"])
        compare_mean = float(compare_timing["mean_s"])
        report["timing_comparison"] = {
            "primary_solver": str(args.solver),
            "compare_solver": str(args.compare_solver),
            "primary_mean_s": primary_mean,
            "compare_mean_s": compare_mean,
            "primary_over_compare": primary_mean / compare_mean if compare_mean > 0.0 else None,
            "compare_over_primary": compare_mean / primary_mean if primary_mean > 0.0 else None,
        }
    report["passed"] = bool(
        report["solution_linf_error"] <= float(args.atol_solution)
        and report["gmg_residual_norm"] <= float(args.atol_residual)
    )
    report["tolerances"] = {
        "atol_solution": float(args.atol_solution),
        "atol_residual": float(args.atol_residual),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(_json_value(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    print(json.dumps(_json_value(report), indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


def _solve_structured_one(
    coeffs,
    rhs,
    diag,
    static,
    *,
    levels,
    tol: float,
    atol: float,
    maxiter: int,
    preconditioner_precision: str,
):
    solution, diagnostics = solve_field_operator_gmg_structured_batched(
        coeffs[None, :],
        rhs[None, :],
        diag[None, :],
        static,
        level_operators=_batch_levels(levels),
        tol=tol,
        atol=atol,
        maxiter=maxiter,
        preconditioner_precision=preconditioner_precision,
    )
    return solution[0], diagnostics


def _time_solver(
    solver: str,
    coeffs,
    rhs,
    diag,
    static,
    *,
    levels,
    tol: float,
    atol: float,
    maxiter: int,
    preconditioner_precision: str,
    warmup: int,
    repeats: int,
):
    import jax

    solve = jax.jit(
        lambda: _solve_backend_one(
            solver,
            coeffs,
            rhs,
            diag,
            static,
            levels=levels,
            tol=tol,
            atol=atol,
            maxiter=maxiter,
            preconditioner_precision=preconditioner_precision,
        )
    )
    last = solve()
    _block_until_ready(last)
    for _ in range(max(0, int(warmup))):
        last = solve()
        _block_until_ready(last)
    times = []
    for _ in range(max(1, int(repeats))):
        t0 = time.perf_counter()
        last = solve()
        _block_until_ready(last)
        times.append(time.perf_counter() - t0)
    return last[0], last[1], {
        "warmup": int(warmup),
        "repeats": int(repeats),
        "mean_s": float(np.mean(times)),
        "median_s": float(np.median(times)),
        "min_s": float(np.min(times)),
        "max_s": float(np.max(times)),
        "times_s": [float(item) for item in times],
    }


def _solve_backend_one(
    solver: str,
    coeffs,
    rhs,
    diag,
    static,
    *,
    levels,
    tol: float,
    atol: float,
    maxiter: int,
    preconditioner_precision: str,
):
    if solver == "jax_gmg_structured":
        return _solve_structured_one(
            coeffs,
            rhs,
            diag,
            static,
            levels=levels,
            tol=tol,
            atol=atol,
            maxiter=maxiter,
            preconditioner_precision=preconditioner_precision,
        )
    if solver == "jax_gmg":
        return solve_field_operator_gmg(
            coeffs,
            rhs,
            diag,
            static,
            level_operators=levels,
            tol=tol,
            atol=atol,
            maxiter=maxiter,
        )
    raise ValueError(f"unsupported solver {solver!r}")


def _effective_solver_name(solver: str) -> str:
    return "structured_bicgstab_gmg" if solver == "jax_gmg_structured" else "bicgstab_gmg"


def _block_until_ready(value) -> None:
    import jax

    for leaf in jax.tree_util.tree_leaves(value):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


def _batch_levels(levels):
    return tuple(
        {
            "coeffs": level["coeffs"][None, :],
            "diag": level["diag"][None, :],
        }
        for level in levels
    )


def _diag_get(diagnostics, name: str):
    if isinstance(diagnostics, dict):
        return diagnostics[name]
    return getattr(diagnostics, name)


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if hasattr(value, "shape"):
        arr = np.asarray(value)
        if arr.shape == ():
            return arr.item()
        return arr.tolist()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
