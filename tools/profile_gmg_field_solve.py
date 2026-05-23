#!/usr/bin/env python
"""Profile JAX field-equation assembly and solves without the full RK loop."""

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

from refactor.execution.jax.field_assembly import (  # noqa: E402
    solve_assembled_direct_arrays,
    solve_field_operator_gmg,
)
from refactor.execution.jax.operators import field_inputs  # noqa: E402
from refactor.execution.jax.stage import (  # noqa: E402
    field_operator_hierarchies_for_stage,
    field_systems_for_stage,
)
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


def _timed(fn) -> tuple[Any, float]:
    t0 = time.perf_counter()
    value = fn()
    _block(value)
    return value, time.perf_counter() - t0


def _stats(values: list[float]) -> dict[str, Any]:
    return {
        "times_s": values,
        "mean_s": float(np.mean(values)),
        "min_s": float(np.min(values)),
        "max_s": float(np.max(values)),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("refactor/audit_ref/default/params_in.txt"))
    parser.add_argument("--mesh", type=Path, default=Path("refactor/audit_ref/default/mesh.nc"))
    parser.add_argument("--equilibrium", type=Path, default=Path("refactor/audit_ref/default/TCV-X21.nc"))
    parser.add_argument("--field-solver", choices=("jax_direct", "jax_gmg"), default="jax_gmg")
    parser.add_argument("--n-levels", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    parser.add_argument("--iterative-atol", type=float, default=1.0e-12)
    parser.add_argument("--iterative-maxiter", type=int, default=15)
    parser.add_argument("--gmg-presweeps", type=int, default=None)
    parser.add_argument("--gmg-postsweeps", type=int, default=None)
    parser.add_argument("--gmg-coarsest-sweeps", type=int, default=None)
    parser.add_argument("--jit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile-cache-dir", type=Path, default=Path("refactor/.jax_compile_cache"))
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    if args.compile_cache:
        args.compile_cache_dir.mkdir(parents=True, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", str(args.compile_cache_dir))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)

    setup_t0 = time.perf_counter()
    context = build_static_context_from_ref(
        params_path=args.params,
        mesh_path=args.mesh,
        equilibrium_path=args.equilibrium,
    )
    if args.n_levels is not None:
        if int(args.n_levels) < 1:
            raise ValueError("--n-levels must be >= 1")
        context = replace(
            context,
            run=replace(context.run, mesh=replace(context.run.mesh, n_levels=int(args.n_levels))),
        )
    static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
    _override_gmg_sweeps(static, args)
    state = initialize_jax_state(context, static)
    _block(state)
    setup_s = time.perf_counter() - setup_t0

    inputs, field_inputs_s = _timed(lambda: field_inputs(state.f, static))

    if args.field_solver == "jax_gmg" and int(static.field_solver_arrays.get("gmg_n_levels", 1)) <= 1:
        raise ValueError("jax_gmg field profile requires n_levels > 1")

    if args.field_solver == "jax_gmg":
        assemble = lambda: _assemble_gmg_fields(inputs, static, jnp)
        solve_qn = lambda assembled: _solve_gmg_equation(
            assembled[0],
            assembled[1],
            assembled[2],
            assembled[3],
            static,
            tol=float(args.iterative_tol),
            atol=float(args.iterative_atol),
            maxiter=int(args.iterative_maxiter),
        )
        solve_amp = lambda assembled: _solve_gmg_equation(
            assembled[4],
            assembled[5],
            assembled[6],
            assembled[7],
            static,
            tol=float(args.iterative_tol),
            atol=float(args.iterative_atol),
            maxiter=int(args.iterative_maxiter),
        )
    else:
        assemble = lambda: _assemble_direct_fields(inputs, static, jnp)
        solve_qn = lambda assembled: _solve_direct_equation(assembled[0], assembled[1], static)
        solve_amp = lambda assembled: _solve_direct_equation(assembled[2], assembled[3], static)
    if args.jit:
        assemble = jax.jit(assemble)
        solve_qn = jax.jit(solve_qn)
        solve_amp = jax.jit(solve_amp)

    for index in range(int(args.warmup)):
        print(f"[warmup] field solve {index + 1}/{int(args.warmup)}...", flush=True)
        assembled = assemble()
        _block((solve_qn(assembled), solve_amp(assembled)))

    assembly_times: list[float] = []
    qn_solve_times: list[float] = []
    amp_solve_times: list[float] = []
    total_times: list[float] = []
    last_solution = None
    for index in range(int(args.repeats)):
        print(f"[measure] field solve {index + 1}/{int(args.repeats)}...", flush=True)
        total_t0 = time.perf_counter()
        assembled, assembly_s = _timed(assemble)
        qn, qn_s = _timed(lambda: solve_qn(assembled))
        amp, amp_s = _timed(lambda: solve_amp(assembled))
        total_s = time.perf_counter() - total_t0
        assembly_times.append(assembly_s)
        qn_solve_times.append(qn_s)
        amp_solve_times.append(amp_s)
        total_times.append(total_s)
        last_solution = (qn, amp)
        print(
            f"[measure] assembly={assembly_s:.6f}s qn={qn_s:.6f}s "
            f"amp={amp_s:.6f}s total={total_s:.6f}s",
            flush=True,
        )

    qn_diag, amp_diag = last_solution[0][1], last_solution[1][1]
    report = {
        "schema": "genejax.profile.field_solve.v1",
        "params": args.params,
        "mesh": args.mesh,
        "equilibrium": args.equilibrium,
        "field_solver": args.field_solver,
        "n_levels_override": args.n_levels,
        "shape": tuple(int(x) for x in state.f.shape),
        "n_phi": int(static.n_phi),
        "solver_config": _solver_config_report(static),
        "setup_s": setup_s,
        "field_inputs_s": field_inputs_s,
        "warmup": int(args.warmup),
        "repeats": int(args.repeats),
        "jit": bool(args.jit),
        "assembly": _stats(assembly_times),
        "quasineutrality_solve": _stats(qn_solve_times),
        "ampere_solve": _stats(amp_solve_times),
        "total": _stats(total_times),
        "quasineutrality_residual_norm": jnp.max(jnp.asarray(qn_diag.max_residual_norm)),
        "quasineutrality_relative_residual": jnp.max(jnp.asarray(qn_diag.max_relative_residual)),
        "ampere_residual_norm": jnp.max(jnp.asarray(amp_diag.max_residual_norm)),
        "ampere_relative_residual": jnp.max(jnp.asarray(amp_diag.max_relative_residual)),
    }
    _print_report(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(_json_value(report), indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.output}")
    return 0


def _assemble_gmg_fields(inputs, static, jnp):
    n_phi = int(static.n_phi)

    def assemble_plane(phi_index):
        return field_operator_hierarchies_for_stage(inputs, static, phi_index)

    return jax_vmap(jnp, assemble_plane, n_phi)


def _assemble_direct_fields(inputs, static, jnp):
    n_phi = int(static.n_phi)

    def assemble_plane(phi_index):
        return field_systems_for_stage(inputs, static, phi_index)

    return jax_vmap(jnp, assemble_plane, n_phi)


def jax_vmap(jnp, fn, n_phi: int):
    import jax

    return jax.vmap(fn)(jnp.arange(n_phi, dtype=jnp.int32))


def _solve_gmg_equation(coeffs, rhs, diag, levels, static, *, tol: float, atol: float, maxiter: int):
    import jax

    def solve_one(items):
        plane_coeffs, plane_rhs, plane_diag, plane_levels = items
        return solve_field_operator_gmg(
            plane_coeffs,
            plane_rhs,
            plane_diag,
            static,
            level_operators=plane_levels,
            tol=tol,
            atol=atol,
            maxiter=maxiter,
        )

    return jax.lax.map(solve_one, (coeffs, rhs, diag, levels))


def _solve_direct_equation(data, rhs, static):
    import jax

    def solve_one(items):
        plane_data, plane_rhs = items
        return solve_assembled_direct_arrays(plane_data, plane_rhs, static)

    return jax.lax.map(solve_one, (data, rhs))


def _solver_config_report(static) -> dict[str, Any]:
    levels = static.field_solver_arrays.get("gmg_hierarchy", ())
    return {
        "gmg_n_levels": int(static.field_solver_arrays.get("gmg_n_levels", 1)),
        "gmg_level_points": [int(level["n_points"]) for level in levels],
        "gmg_presweeps": int(static.field_solver_arrays.get("gmg_presweeps", 0)),
        "gmg_postsweeps": int(static.field_solver_arrays.get("gmg_postsweeps", 0)),
        "gmg_coarsest_solver": "jacobi",
        "gmg_coarsest_sweeps": int(static.field_solver_arrays.get("gmg_coarsest_sweeps", 0)),
    }


def _override_gmg_sweeps(static, args) -> None:
    if args.gmg_presweeps is not None:
        static.field_solver_arrays["gmg_presweeps"] = int(args.gmg_presweeps)
    if args.gmg_postsweeps is not None:
        static.field_solver_arrays["gmg_postsweeps"] = int(args.gmg_postsweeps)
    if args.gmg_coarsest_sweeps is not None:
        static.field_solver_arrays["gmg_coarsest_sweeps"] = int(args.gmg_coarsest_sweeps)


def _print_report(report: dict[str, Any]) -> None:
    print("\nJAX field solve profile")
    print(f"shape: {tuple(report['shape'])}")
    print(f"solver: {report['field_solver']} jit={report['jit']}")
    cfg = report["solver_config"]
    print(
        "GMG config: "
        f"levels={cfg['gmg_n_levels']} points={cfg['gmg_level_points']} "
        f"sweeps={cfg['gmg_presweeps']}/{cfg['gmg_postsweeps']} "
        f"coarsest={cfg['gmg_coarsest_solver']}:{cfg['gmg_coarsest_sweeps']}"
    )
    print(f"setup: {report['setup_s']:.6f}s field_inputs: {report['field_inputs_s']:.6f}s")
    print(
        "measured: "
        f"total_mean={report['total']['mean_s']:.6f}s "
        f"assembly_mean={report['assembly']['mean_s']:.6f}s "
        f"qn_mean={report['quasineutrality_solve']['mean_s']:.6f}s "
        f"amp_mean={report['ampere_solve']['mean_s']:.6f}s"
    )
    print(
        "residuals: "
        f"qn={float(report['quasineutrality_residual_norm']):.6e} "
        f"amp={float(report['ampere_residual_norm']):.6e}"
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
