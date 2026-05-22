#!/usr/bin/env python
"""Audit one JAX field equation solve: direct reference vs matrix-free GMG."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refactor.execution.jax.field_assembly import (  # noqa: E402
    solve_assembled_jax_direct_arrays,
)
from refactor.execution.jax.operators import field_inputs_jax  # noqa: E402
from refactor.execution.jax.stage import (  # noqa: E402
    field_operator_hierarchies_for_stage_jax,
    field_systems_for_stage_jax,
)
from refactor.numerics.gmg_linear_solves import (  # noqa: E402
    field_operator_residual_jax,
    solve_field_operator_jax_gmg,
)
from refactor.runtime.adapters.jax_execution import build_jax_static_context, initialize_jax_state  # noqa: E402
from refactor.runtime.context import build_static_context_from_ref  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("refactor/audit_ref/default/params_in.txt"))
    parser.add_argument("--mesh", type=Path, default=Path("refactor/audit_ref/generated/mesh_jax.nc"))
    parser.add_argument("--equilibrium", type=Path, default=Path("refactor/audit_ref/default/TCV-X21.nc"))
    parser.add_argument("--equation", choices=("quasineutrality", "ampere"), default="quasineutrality")
    parser.add_argument("--phi-index", type=int, default=0)
    parser.add_argument("--n-levels", type=int, default=3)
    parser.add_argument("--maxiter", type=int, default=15)
    parser.add_argument("--solver-tol", type=float, default=1.0e-10)
    parser.add_argument("--solver-atol", type=float, default=1.0e-12)
    parser.add_argument("--atol-solution", type=float, default=1.0e-8)
    parser.add_argument("--atol-residual", type=float, default=1.0e-8)
    parser.add_argument("--output", type=Path, default=Path("refactor/audit_ref/reports/field_solver_gmg_audit.json"))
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
    inputs = field_inputs_jax(state.f, static)

    phi_index = int(args.phi_index)
    if not (0 <= phi_index < int(static.n_phi)):
        raise ValueError(f"--phi-index must be in [0, {int(static.n_phi)})")

    qn_data, qn_rhs, amp_data, amp_rhs = field_systems_for_stage_jax(inputs, static, phi_index)
    (
        qn_h_coeffs,
        qn_h_rhs,
        qn_h_diag,
        qn_levels,
        amp_h_coeffs,
        amp_h_rhs,
        amp_h_diag,
        amp_levels,
    ) = field_operator_hierarchies_for_stage_jax(inputs, static, phi_index)
    if args.equation == "quasineutrality":
        data, direct_rhs = qn_data, qn_rhs
        coeffs, rhs, diag = qn_h_coeffs, qn_h_rhs, qn_h_diag
        levels = qn_levels
    else:
        data, direct_rhs = amp_data, amp_rhs
        coeffs, rhs, diag = amp_h_coeffs, amp_h_rhs, amp_h_diag
        levels = amp_levels

    direct_solution, direct_diag = solve_assembled_jax_direct_arrays(data, direct_rhs, static)
    if int(args.n_levels) == 1:
        gmg_solution = direct_solution
        gmg_diag = direct_diag
        effective_solver = "jax_direct_coarsest"
    else:
        gmg_solution, gmg_diag = solve_field_operator_jax_gmg(
            coeffs,
            rhs,
            diag,
            static,
            level_operators=levels,
            tol=float(args.solver_tol),
            atol=float(args.solver_atol),
            maxiter=int(args.maxiter),
        )
        effective_solver = "bicgstab_gmg"

    direct_solution.block_until_ready()
    gmg_solution.block_until_ready()
    diff = gmg_solution - direct_solution
    gmg_residual = field_operator_residual_jax(coeffs, gmg_solution, rhs, static)
    direct_mf_residual = field_operator_residual_jax(coeffs, direct_solution, rhs, static)
    rhs_norm = jnp.linalg.norm(rhs)
    diff_norm = jnp.linalg.norm(diff)
    direct_norm = jnp.linalg.norm(direct_solution)
    report = {
        "schema": "genejax.field_solver_gmg_audit.v1",
        "equation": args.equation,
        "phi_index": phi_index,
        "n_levels": int(args.n_levels),
        "krylov": "bicgstab",
        "maxiter": int(args.maxiter),
        "solver_tol": float(args.solver_tol),
        "solver_atol": float(args.solver_atol),
        "effective_solver": effective_solver,
        "n_points": int(static.field_solver_arrays["n_points"]),
        "hierarchy_points": [
            int(level["n_points"]) for level in static.field_solver_arrays["gmg_hierarchy"]
        ],
        "rhs_norm": float(rhs_norm),
        "direct_residual_norm": float(direct_diag.max_residual_norm),
        "direct_relative_residual": float(direct_diag.max_relative_residual),
        "direct_matrix_free_residual_norm": float(jnp.linalg.norm(direct_mf_residual)),
        "gmg_residual_norm": float(gmg_diag["max_residual_norm"]),
        "gmg_relative_residual": float(gmg_diag["max_relative_residual"]),
        "gmg_residual_linf": float(jnp.max(jnp.abs(gmg_residual))),
        "solution_l2_error": float(diff_norm),
        "solution_relative_l2_error": float(diff_norm / jnp.maximum(direct_norm, jnp.asarray(1.0e-300, dtype=jnp.float64))),
        "solution_linf_error": float(jnp.max(jnp.abs(diff))),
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
