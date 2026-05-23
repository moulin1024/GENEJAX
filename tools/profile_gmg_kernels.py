#!/usr/bin/env python
"""Profile internal JAX GMG kernels for one assembled field equation."""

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

import refactor.numerics.gmg_linear_solves.jax as gmg  # noqa: E402
from refactor.execution.jax.field_assembly import solve_field_operator_gmg  # noqa: E402
from refactor.execution.jax.operators import field_inputs  # noqa: E402
from refactor.execution.jax.stage import field_operator_hierarchies_for_stage  # noqa: E402
from refactor.runtime.adapters.jax_execution import build_jax_static_context, initialize_jax_state  # noqa: E402
from refactor.runtime.context import build_static_context_from_ref  # noqa: E402


def _block(value: Any) -> None:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
        return
    if isinstance(value, dict):
        for item in value.values():
            _block(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _block(item)


def _time_call(fn, *, repeats: int) -> dict[str, Any]:
    times = []
    last = None
    for _ in range(int(repeats)):
        t0 = time.perf_counter()
        last = fn()
        _block(last)
        times.append(time.perf_counter() - t0)
    return {
        "times_s": times,
        "mean_s": float(np.mean(times)),
        "min_s": float(np.min(times)),
        "max_s": float(np.max(times)),
        "last": last,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("refactor/audit_ref/default/params_in.txt"))
    parser.add_argument("--mesh", type=Path, default=Path("refactor/audit_ref/default/mesh.nc"))
    parser.add_argument("--equilibrium", type=Path, default=Path("refactor/audit_ref/default/TCV-X21.nc"))
    parser.add_argument("--n-levels", type=int, default=4)
    parser.add_argument("--equation", choices=("quasineutrality", "ampere"), default="quasineutrality")
    parser.add_argument("--phi-index", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--tol", type=float, default=1.0e-10)
    parser.add_argument("--atol", type=float, default=1.0e-12)
    parser.add_argument("--maxiter", type=int, default=15)
    parser.add_argument("--gmg-presweeps", type=int, default=None)
    parser.add_argument("--gmg-postsweeps", type=int, default=None)
    parser.add_argument("--gmg-coarsest-sweeps", type=int, default=None)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    context = build_static_context_from_ref(
        params_path=args.params,
        mesh_path=args.mesh,
        equilibrium_path=args.equilibrium,
    )
    context = replace(
        context,
        run=replace(context.run, mesh=replace(context.run.mesh, n_levels=int(args.n_levels))),
    )
    static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
    _override_gmg_sweeps(static, args)
    state = initialize_jax_state(context, static)
    inputs = field_inputs(state.f, static)
    _block((state, inputs))

    assembled = field_operator_hierarchies_for_stage(inputs, static, int(args.phi_index))
    if args.equation == "quasineutrality":
        coeffs, rhs, diag, levels = assembled[:4]
    else:
        coeffs, rhs, diag, levels = assembled[4:]
    _block((coeffs, rhs, diag, levels))

    x0 = jnp.zeros_like(rhs)
    kernel_repeats = int(args.repeats)

    matvec_kernel = jax.jit(lambda x: gmg._field_matvec_matrix_free(coeffs, x, static))
    vcycle_kernel = jax.jit(
        lambda rhs_values: gmg._gmg_vcycle_preconditioner(
            coeffs, rhs_values, diag, static, level_operators=levels
        )
    )
    solve_kernel = jax.jit(
        lambda: solve_field_operator_gmg(
            coeffs,
            rhs,
            diag,
            static,
            level_operators=levels,
            tol=float(args.tol),
            atol=float(args.atol),
            maxiter=int(args.maxiter),
        )
    )
    # Warm the compiled paths before measuring.
    _block(matvec_kernel(x0))
    _block(vcycle_kernel(rhs))
    _block(solve_kernel())

    matvec = _time_call(lambda: matvec_kernel(x0), repeats=kernel_repeats)
    vcycle = _time_call(lambda: vcycle_kernel(rhs), repeats=kernel_repeats)
    solve = _time_call(lambda: solve_kernel(), repeats=kernel_repeats)

    level_rhs = _rhs_by_level(rhs, static)
    level_diag = [diag] + [levels[index]["diag"] for index in range(1, int(args.n_levels))]
    level_reports = []
    for level_index in range(int(args.n_levels)):
        n_sweeps = (
            int(static.field_solver_arrays["gmg_coarsest_sweeps"])
            if level_index == int(args.n_levels) - 1
            else int(static.field_solver_arrays["gmg_presweeps"])
        )
        level = static.field_solver_arrays["gmg_hierarchy"][level_index]
        x_level = jnp.zeros((int(level["n_points"]),), dtype=jnp.float64)
        smoother_kernel = jax.jit(
            lambda rhs_values, diag_values, x_values, level_index=level_index, n_sweeps=n_sweeps: gmg._level_weighted_jacobi_smoother(
                coeffs,
                rhs_values,
                diag_values,
                x_values,
                static,
                level_index,
                n_sweeps=n_sweeps,
                level_operators=levels,
            )
        )
        level_matvec_kernel = jax.jit(
            lambda x_values, level_index=level_index: gmg._hierarchy_matvec(
                coeffs, static, level_index, x_values, level_operators=levels
            )
        )
        _block(smoother_kernel(level_rhs[level_index], level_diag[level_index], x_level))
        smoother = _time_call(
            lambda level_index=level_index, x_level=x_level: smoother_kernel(
                level_rhs[level_index], level_diag[level_index], x_level
            ),
            repeats=kernel_repeats,
        )
        _block(level_matvec_kernel(x_level))
        level_matvec = _time_call(
            lambda x_level=x_level: level_matvec_kernel(x_level),
            repeats=kernel_repeats,
        )
        level_reports.append(
            {
                "level": level_index + 1,
                "n_points": int(level["n_points"]),
                "n_sweeps": int(n_sweeps),
                "smoother_s": _without_last(smoother),
                "matvec_s": _without_last(level_matvec),
            }
        )

    solution, diagnostics = solve["last"]
    report = {
        "schema": "genejax.profile.gmg_kernels.v1",
        "equation": args.equation,
        "phi_index": int(args.phi_index),
        "n_levels": int(args.n_levels),
        "hierarchy_points": [
            int(level["n_points"]) for level in static.field_solver_arrays["gmg_hierarchy"]
        ],
        "presweeps": int(static.field_solver_arrays["gmg_presweeps"]),
        "postsweeps": int(static.field_solver_arrays["gmg_postsweeps"]),
        "coarsest_sweeps": int(static.field_solver_arrays["gmg_coarsest_sweeps"]),
        "matvec_s": _without_last(matvec),
        "vcycle_s": _without_last(vcycle),
        "solve_s": _without_last(solve),
        "estimated_vcycles_per_solve": float(solve["mean_s"] / max(vcycle["mean_s"], 1.0e-300)),
        "levels": level_reports,
        "residual_norm": diagnostics.max_residual_norm,
        "relative_residual": diagnostics.max_relative_residual,
    }
    _print_report(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(_json_value(report), indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.output}")
    return 0


def _rhs_by_level(rhs, static):
    values = [rhs]
    level_rhs = rhs
    levels = static.field_solver_arrays["gmg_hierarchy"]
    for level_index in range(int(static.field_solver_arrays["gmg_n_levels"]) - 1):
        level_rhs = gmg._restrict_to_coarse(level_rhs, levels[level_index])
        values.append(level_rhs)
    return values


def _without_last(result: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if key != "last"}


def _override_gmg_sweeps(static, args) -> None:
    if args.gmg_presweeps is not None:
        static.field_solver_arrays["gmg_presweeps"] = int(args.gmg_presweeps)
    if args.gmg_postsweeps is not None:
        static.field_solver_arrays["gmg_postsweeps"] = int(args.gmg_postsweeps)
    if args.gmg_coarsest_sweeps is not None:
        static.field_solver_arrays["gmg_coarsest_sweeps"] = int(args.gmg_coarsest_sweeps)


def _print_report(report: dict[str, Any]) -> None:
    print("\nGMG kernel profile")
    print(f"equation={report['equation']} levels={report['hierarchy_points']}")
    print(
        f"matvec={report['matvec_s']['mean_s']:.6f}s "
        f"vcycle={report['vcycle_s']['mean_s']:.6f}s "
        f"solve={report['solve_s']['mean_s']:.6f}s "
        f"solve/vcycle={report['estimated_vcycles_per_solve']:.2f}"
    )
    for level in report["levels"]:
        print(
            f"level {level['level']} n={level['n_points']} sweeps={level['n_sweeps']} "
            f"smoother={level['smoother_s']['mean_s']:.6f}s "
            f"matvec={level['matvec_s']['mean_s']:.6f}s"
        )
    print(
        "residuals: "
        f"abs={float(report['residual_norm']):.6e} "
        f"rel={float(report['relative_residual']):.6e}"
    )


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "shape"):
        arr = np.asarray(value)
        if arr.shape == ():
            return arr.item()
        return arr.tolist()
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())
