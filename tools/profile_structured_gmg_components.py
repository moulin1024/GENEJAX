#!/usr/bin/env python
"""Profile structured JAX GMG components on a real assembled field batch."""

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

import genejax.numerics.gmg_linear_solves.jax as gmg  # noqa: E402
import genejax.numerics.gmg_linear_solves.structured_jax as sgmg  # noqa: E402
from genejax.jax.operators import field_inputs  # noqa: E402
from genejax.jax.stage import field_operator_hierarchies_for_stage  # noqa: E402
from genejax.workflows.context import build_static_context_from_ref  # noqa: E402
from genejax.workflows.jax_runtime import build_jax_static_context, initialize_jax_state  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("data/audit_ref/default/params_in.txt"))
    parser.add_argument("--mesh", type=Path, default=Path("data/audit_ref/default/mesh.nc"))
    parser.add_argument("--equilibrium", type=Path, default=Path("data/audit_ref/default/TCV-X21.nc"))
    parser.add_argument("--n-levels", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    parser.add_argument("--iterative-atol", type=float, default=1.0e-12)
    parser.add_argument("--iterative-maxiter", type=int, default=15)
    parser.add_argument("--gmg-presweeps", type=int, default=None)
    parser.add_argument("--gmg-postsweeps", type=int, default=None)
    parser.add_argument("--gmg-coarsest-sweeps", type=int, default=None)
    parser.add_argument("--preconditioner-precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--compile-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile-cache-dir", type=Path, default=Path(".jax_compile_cache"))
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
        context = replace(
            context,
            run=replace(context.run, mesh=replace(context.run.mesh, n_levels=int(args.n_levels))),
        )
    static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
    _override_gmg_sweeps(static, args)
    state = initialize_jax_state(context, static)
    inputs = field_inputs(state.f, static)
    assembled = _assemble_batched_systems(inputs, static, jnp)
    coeffs, rhs, diag, level_operators = assembled
    _block((state, inputs, assembled))
    dense_levels = sgmg._dense_level_operators(level_operators, static)
    rhs_dense = sgmg._compressed_to_dense_batched(rhs, dense_levels[0]["level"]["structured"])
    diag_dense = sgmg._compressed_to_dense_batched(diag, dense_levels[0]["level"]["structured"])
    precond_levels = dense_levels
    precond_diag = diag_dense
    if args.preconditioner_precision == "fp32":
        precond_levels = sgmg._dense_level_operators(
            sgmg._operator_hierarchy_as_dtype(level_operators, jnp.float32),
            static,
        )
        precond_diag = diag_dense.astype(jnp.float32)
    rhs_levels = _rhs_dense_levels(rhs_dense, dense_levels)
    setup_s = time.perf_counter() - setup_t0

    kernels = _build_kernels(
        jax,
        jnp,
        sgmg,
        static,
        dense_levels,
        rhs_dense,
        diag_dense,
        precond_levels,
        precond_diag,
        rhs_levels,
        args,
    )
    _warmup(kernels, repeats=int(args.warmup))

    reports = {name: _time_call(fn, repeats=int(args.repeats)) for name, fn in kernels.items()}
    solve_iterations = _solve_iterations(reports.get("solve_tile", {}).get("last"))
    report = {
        "schema": "genejax.profile.structured_gmg_components.v1",
        "params": args.params,
        "mesh": args.mesh,
        "equilibrium": args.equilibrium,
        "shape": tuple(int(x) for x in state.f.shape),
        "batch_size": int(rhs.shape[0]),
        "n_phi": int(static.n_phi),
        "setup_s": setup_s,
        "solver_config": _solver_config_report(static),
        "components": {name: _without_last(value) for name, value in reports.items()},
        "solve_iterations": solve_iterations,
        "estimated_solve_preconditioner_calls": None
        if solve_iterations is None
        else 2 * int(solve_iterations),
        "level_shapes": [
            (
                int(level["level"]["structured"]["shape_i"]),
                int(level["level"]["structured"]["shape_j"]),
            )
            for level in dense_levels
        ],
        "level_points": [int(level["level"]["n_points"]) for level in dense_levels],
    }
    _print_report(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(_json_value(report), indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.output}")
    return 0


def _assemble_batched_systems(inputs, static, jnp):
    import jax

    assembled = jax.vmap(
        lambda phi_index: field_operator_hierarchies_for_stage(inputs, static, phi_index)
    )(jnp.arange(int(static.n_phi), dtype=jnp.int32))
    qn_coeffs, qn_rhs, qn_diag, qn_levels, amp_coeffs, amp_rhs, amp_diag, amp_levels = assembled
    batch_shape = (2, int(static.n_phi))
    coeffs = _flatten_field_solve_batch(_stack_system_axis(qn_coeffs, amp_coeffs), batch_shape)
    rhs = _flatten_field_solve_batch(_stack_system_axis(qn_rhs, amp_rhs), batch_shape)
    diag = _flatten_field_solve_batch(_stack_system_axis(qn_diag, amp_diag), batch_shape)
    levels = tuple(
        {
            "coeffs": _flatten_field_solve_batch(
                _stack_system_axis(qn_level["coeffs"], amp_level["coeffs"]),
                batch_shape,
            ),
            "diag": _flatten_field_solve_batch(
                _stack_system_axis(qn_level["diag"], amp_level["diag"]),
                batch_shape,
            ),
        }
        for qn_level, amp_level in zip(qn_levels, amp_levels, strict=True)
    )
    return coeffs, rhs, diag, levels


def _build_kernels(
    jax,
    jnp,
    sgmg_module,
    static,
    dense_levels,
    rhs_dense,
    diag_dense,
    precond_levels,
    precond_diag,
    rhs_levels,
    args,
):
    kernels = {}
    zeros = [jnp.zeros_like(rhs_level) for rhs_level in rhs_levels]
    finest_shape = rhs_dense.shape[1:]
    rhs_flat = sgmg_module._dense_to_flat(rhs_dense)
    zeros_flat = jnp.zeros_like(rhs_flat)

    def matvec_flat(x_flat):
        x_dense = sgmg_module._flat_to_dense(x_flat, finest_shape)
        return sgmg_module._dense_to_flat(
            sgmg_module._dense_level_matvec(
                dense_levels[0]["coeffs"],
                x_dense,
                dense_levels[0]["level"],
            )
        )

    def precondition_dense(x_dense):
        if args.preconditioner_precision == "fp32":
            out = sgmg_module._dense_gmg_vcycle_preconditioner(
                x_dense.astype(jnp.float32),
                precond_diag,
                precond_levels,
                static,
                presweeps_override=args.gmg_presweeps,
                postsweeps_override=args.gmg_postsweeps,
                coarsest_sweeps_override=args.gmg_coarsest_sweeps,
            )
            return out.astype(x_dense.dtype)
        return sgmg_module._dense_gmg_vcycle_preconditioner(
            x_dense,
            precond_diag,
            precond_levels,
            static,
            presweeps_override=args.gmg_presweeps,
            postsweeps_override=args.gmg_postsweeps,
            coarsest_sweeps_override=args.gmg_coarsest_sweeps,
        )

    def precondition_flat(x_flat):
        x_dense = sgmg_module._flat_to_dense(x_flat, finest_shape)
        return sgmg_module._dense_to_flat(precondition_dense(x_dense))

    def one_bicgstab_iteration():
        x = zeros_flat
        r = rhs_flat - matvec_flat(x)
        r_hat = r
        rho_old = jnp.ones((rhs_flat.shape[0],), dtype=rhs_flat.dtype)
        alpha_old = jnp.ones((rhs_flat.shape[0],), dtype=rhs_flat.dtype)
        omega_old = jnp.ones((rhs_flat.shape[0],), dtype=rhs_flat.dtype)
        v_old = zeros_flat
        p_old = zeros_flat
        eps = jnp.asarray(1.0e-300, dtype=rhs_flat.dtype)
        rho_new = gmg._batched_vdot(r_hat, r)
        beta = gmg._safe_divide(rho_new, rho_old, eps) * gmg._safe_divide(alpha_old, omega_old, eps)
        p = r + beta[:, None] * (p_old - omega_old[:, None] * v_old)
        p_hat = precondition_flat(p)
        v = matvec_flat(p_hat)
        alpha_new = gmg._safe_divide(rho_new, gmg._batched_vdot(r_hat, v), eps)
        s = r - alpha_new[:, None] * v
        s_hat = precondition_flat(s)
        t = matvec_flat(s_hat)
        omega_new = gmg._safe_divide(gmg._batched_vdot(t, s), gmg._batched_vdot(t, t), eps)
        x_next = x + alpha_new[:, None] * p_hat + omega_new[:, None] * s_hat
        r_next = s - omega_new[:, None] * t
        return x_next, gmg._batched_norm(r_next)

    kernels["finest_matvec"] = jax.jit(
        lambda: sgmg_module._dense_level_matvec(
            dense_levels[0]["coeffs"],
            zeros[0],
            dense_levels[0]["level"],
        )
    )
    for level_index, dense_level in enumerate(dense_levels):
        n_sweeps = (
            int(static.field_solver_arrays["gmg_coarsest_sweeps"])
            if level_index == len(dense_levels) - 1
            else int(static.field_solver_arrays["gmg_presweeps"])
        )
        kernels[f"level{level_index + 1}_matvec"] = jax.jit(
            lambda level_index=level_index: sgmg_module._dense_level_matvec(
                dense_levels[level_index]["coeffs"],
                zeros[level_index],
                dense_levels[level_index]["level"],
            )
        )
        kernels[f"level{level_index + 1}_smoother"] = jax.jit(
            lambda level_index=level_index, n_sweeps=n_sweeps: sgmg_module._dense_weighted_jacobi_smoother(
                dense_levels[level_index]["coeffs"],
                rhs_levels[level_index],
                dense_levels[level_index]["diag"],
                zeros[level_index],
                dense_levels[level_index]["level"],
                n_sweeps=int(n_sweeps),
            )
        )
        if level_index < len(dense_levels) - 1:
            kernels[f"level{level_index + 1}_restrict"] = jax.jit(
                lambda level_index=level_index: sgmg_module._dense_restrict_to_coarse(
                    rhs_levels[level_index],
                    dense_levels[level_index]["level"],
                    dense_levels[level_index + 1]["level"],
                )
            )
            kernels[f"level{level_index + 1}_prolong"] = jax.jit(
                lambda level_index=level_index: sgmg_module._dense_prolongate_to_fine(
                    rhs_levels[level_index + 1],
                    dense_levels[level_index]["level"],
                )
            )
    kernels["vcycle"] = jax.jit(lambda: precondition_dense(rhs_dense))
    kernels["krylov_initial_residual"] = jax.jit(lambda: rhs_flat - matvec_flat(zeros_flat))
    kernels["krylov_dot_norm"] = jax.jit(
        lambda: (
            gmg._batched_vdot(rhs_flat, rhs_flat),
            gmg._batched_norm(rhs_flat),
        )
    )
    kernels["krylov_precondition"] = jax.jit(lambda: precondition_flat(rhs_flat))
    kernels["krylov_one_iteration"] = jax.jit(one_bicgstab_iteration)
    kernels["solve_tile"] = jax.jit(
        lambda: sgmg_module.solve_field_operator_gmg_structured_tile_batched(
            _dense_to_compressed_input(dense_levels[0]["coeffs"], dense_levels[0]["level"]),
            _dense_to_compressed_input(rhs_dense, dense_levels[0]["level"]),
            _dense_to_compressed_input(diag_dense, dense_levels[0]["level"]),
            static,
            level_operators=_compressed_level_operators(dense_levels, sgmg_module),
            tol=float(args.iterative_tol),
            atol=float(args.iterative_atol),
            maxiter=int(args.iterative_maxiter),
            preconditioner_precision=str(args.preconditioner_precision),
            gmg_presweeps=args.gmg_presweeps,
            gmg_postsweeps=args.gmg_postsweeps,
            gmg_coarsest_sweeps=args.gmg_coarsest_sweeps,
        )
    )
    return kernels


def _rhs_dense_levels(rhs_dense, dense_levels):
    values = [rhs_dense]
    current = rhs_dense
    for level_index in range(len(dense_levels) - 1):
        current = sgmg._dense_restrict_to_coarse(
            current,
            dense_levels[level_index]["level"],
            dense_levels[level_index + 1]["level"],
        )
        values.append(current)
    return tuple(values)


def _warmup(kernels: dict[str, Any], *, repeats: int) -> None:
    for index in range(int(repeats)):
        print(f"[warmup] component pass {index + 1}/{int(repeats)}", flush=True)
        for fn in kernels.values():
            _block(fn())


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
        "median_s": float(np.median(times)),
        "min_s": float(np.min(times)),
        "max_s": float(np.max(times)),
        "last": last,
    }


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
        return


def _stack_system_axis(first, second):
    import jax.numpy as jnp

    return jnp.stack([first, second], axis=0)


def _flatten_field_solve_batch(value, batch_shape):
    return value.reshape((int(np.prod(batch_shape)),) + value.shape[len(batch_shape) :])


def _dense_to_compressed_input(value, level):
    if value.ndim == 4:
        structured = level["structured"]
        return value[:, structured["inner_i"], structured["inner_j"], :]
    return sgmg._dense_to_compressed_batched(value, level["structured"])


def _compressed_level_operators(dense_levels, sgmg_module):
    return tuple(
        {
            "coeffs": _dense_to_compressed_input(level["coeffs"], level["level"]),
            "diag": sgmg_module._dense_to_compressed_batched(level["diag"], level["level"]["structured"]),
        }
        for level in dense_levels
    )


def _without_last(result: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if key != "last"}


def _solve_iterations(last: Any) -> int | None:
    if not isinstance(last, tuple) or len(last) < 2 or not isinstance(last[1], dict):
        return None
    iterations = last[1].get("iterations")
    if iterations is None:
        return None
    return int(np.asarray(iterations))


def _solver_config_report(static) -> dict[str, Any]:
    levels = static.field_solver_arrays.get("gmg_hierarchy", ())
    return {
        "gmg_n_levels": int(static.field_solver_arrays.get("gmg_n_levels", 1)),
        "gmg_level_points": [int(level["n_points"]) for level in levels],
        "gmg_presweeps": int(static.field_solver_arrays.get("gmg_presweeps", 0)),
        "gmg_postsweeps": int(static.field_solver_arrays.get("gmg_postsweeps", 0)),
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
    print("\nStructured GMG component profile")
    print(f"shape: {tuple(report['shape'])} batch={report['batch_size']}")
    print(f"levels: points={report['level_points']} tiles={report['level_shapes']}")
    if report.get("solve_iterations") is not None:
        print(f"solve iterations: {report['solve_iterations']}")
        print(f"estimated preconditioner calls: {report['estimated_solve_preconditioner_calls']}")
    for name, component in report["components"].items():
        print(
            f"{name:>18}: mean={component['mean_s']:.6f}s "
            f"median={component['median_s']:.6f}s min={component['min_s']:.6f}s"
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
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())
