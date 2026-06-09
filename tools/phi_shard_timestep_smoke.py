#!/usr/bin/env python
"""Run one RK4 timestep from phi-sharded initial restart files."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from genejax.io.params import read_run_config  # noqa: E402
from genejax.io.restart import read_restart_h5  # noqa: E402
from genejax.jax.distributed import (  # noqa: E402
    addressable_phi_shards,
    initialize_jax_distributed_from_environment,
    make_phi_mesh,
    process_summary,
    shutdown_jax_distributed,
    validate_phi_sharding_ready,
)
from genejax.jax.integrator import (  # noqa: E402
    make_solver_state,
    rk4_step,
    rk4_step_phi_sharded_spmd,
    solve_fields_for_state,
    solve_fields_for_state_phi_sharded_spmd,
)
from genejax.jax.types import JaxState  # noqa: E402
from genejax.workflows.context import build_static_context_from_ref  # noqa: E402
from genejax.workflows.jax_runtime import (  # noqa: E402
    build_jax_static_context,
    make_runtime_sharded_initial_jax_state,
    solve_diagnostics_to_dict,
    step_diagnostics_to_dict,
)
from genejax.workflows.run.paths import (  # noqa: E402
    resolve_equilibrium_path as _resolve_equilibrium_path,
    resolve_mesh_path as _resolve_mesh_path,
    resolve_params_path as _resolve_params_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "namelist",
        nargs="?",
        type=Path,
        help="GENEX-style namelist, usually params_in.txt in the case directory.",
    )
    parser.add_argument("--params", type=Path, default=None, help="Legacy alias for the positional namelist.")
    parser.add_argument("--mesh", type=Path, default=None, help="Defaults to mesh.nc next to the namelist.")
    parser.add_argument("--equilibrium", type=Path, default=None)
    parser.add_argument(
        "--sharded-restart-dir",
        type=Path,
        required=True,
        help="Directory containing metadata.json and rank_XXXXXX.h5 sharded initial files.",
    )
    parser.add_argument("--reference-restart", type=Path, default=None, help="Optional full restart for one-step comparison.")
    parser.add_argument("--skip-reference-step", action="store_true")
    parser.add_argument("--spline-backend", choices=("scipy", "parallax-numpy"), default="parallax-numpy")
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument("--field-solver", choices=("multigrid",), default="multigrid")
    parser.add_argument("--n-levels", type=int, default=None, help="Override params_mesh.n_levels for GMG solves.")
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    parser.add_argument("--iterative-atol", type=float, default=1.0e-12)
    parser.add_argument("--iterative-maxiter", type=int, default=15)
    parser.add_argument("--gmg-preconditioner-precision", choices=("fp64", "fp32"), default="fp32")
    parser.add_argument("--phi-partitions", type=int, default=None)
    parser.add_argument("--coordinator-port", type=int, default=None)
    parser.add_argument("--skip-distributed", action="store_true")
    parser.add_argument("--atol", type=float, default=1.0e-9)
    parser.add_argument("--rtol", type=float, default=1.0e-9)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    parser.add_argument("--print-shards", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    params_path = _resolve_params_path(args)
    mesh_path = _resolve_mesh_path(args, params_path)
    equilibrium_path = _resolve_equilibrium_path(args, params_path)
    run = read_run_config(params_path)
    device_backend_hint = _configure_jax_platform_env(run)

    distributed_config = None
    distributed_initialized = False
    if not args.skip_distributed:
        distributed_config = initialize_jax_distributed_from_environment(coordinator_port=args.coordinator_port)
        distributed_initialized = True

    try:
        import jax

        jax.config.update("jax_enable_x64", True)
        print("[phi-step] starting phi-sharded timestep smoke", flush=True)
        print(f"[phi-step] params: {params_path}", flush=True)
        print(f"[phi-step] mesh: {mesh_path}", flush=True)
        print(f"[phi-step] equilibrium: {equilibrium_path}", flush=True)
        print(f"[phi-step] sharded restart dir: {args.sharded_restart_dir}", flush=True)
        print(f"[phi-step] device backend hint: {device_backend_hint}", flush=True)
        print(f"[phi-step] jax backend: {jax.default_backend()}", flush=True)
        print(f"[phi-step] process: {process_summary()}", flush=True)
        if distributed_config is not None:
            print(f"[phi-step] distributed: {asdict(distributed_config)}", flush=True)

        setup_t0 = perf_counter()
        context = build_static_context_from_ref(
            params_path=params_path,
            mesh_path=mesh_path,
            equilibrium_path=equilibrium_path,
            spline_backend=args.spline_backend,
            rk4_substeps=args.rk4_substeps,
        )
        context = _with_n_levels(context, args.n_levels)
        static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
        phi_partitions = int(args.phi_partitions or len(jax.devices()))
        phi_mesh = make_phi_mesh(phi_partitions=phi_partitions)
        state = make_runtime_sharded_initial_jax_state(args.sharded_restart_dir, context, phi_mesh)
        validate_phi_sharding_ready(state, phi_partitions=phi_partitions)
        shards = addressable_phi_shards(state.f)
        solver_state = make_solver_state(
            field_solver=str(args.field_solver),
            ohms_law_backend=str(args.field_solver),
            iterative_tol=float(args.iterative_tol),
            iterative_atol=float(args.iterative_atol),
            iterative_maxiter=int(args.iterative_maxiter),
            gmg_preconditioner_precision=str(args.gmg_preconditioner_precision),
        )
        setup_s = perf_counter() - setup_t0
        print(f"[phi-step] phi_partitions: {phi_partitions}", flush=True)
        print(f"[phi-step] f sharding: {state.f.sharding}", flush=True)
        print(f"[phi-step] addressable phi shards: {len(shards)}", flush=True)

        initial_solve_t0 = perf_counter()
        solved_initial, initial_solve_diag = solve_fields_for_state_phi_sharded_spmd(
            state,
            static,
            solver_state,
            phi_mesh,
        )
        _block((solved_initial.phi, solved_initial.apar, solved_initial.bpar, initial_solve_diag))
        initial_solve_s = perf_counter() - initial_solve_t0
        print(f"[phi-step] initial field solve elapsed: {initial_solve_s:.6f}s", flush=True)

        step_t0 = perf_counter()
        next_state, step_diag = rk4_step_phi_sharded_spmd(solved_initial, static, phi_mesh, solver_state=solver_state)
        _block((next_state, step_diag))
        step_s = perf_counter() - step_t0
        print(f"[phi-step] sharded RK4 step elapsed: {step_s:.6f}s", flush=True)

        reference_state = None
        reference_diag = None
        reference_initial_solve_s = None
        reference_step_s = None
        reference_s = None
        if args.reference_restart is not None and not args.skip_reference_step:
            ref_t0 = perf_counter()
            reference_initial = _read_full_restart_state(args.reference_restart)
            ref_solve_t0 = perf_counter()
            reference_initial, _reference_initial_diag = solve_fields_for_state(reference_initial, static, solver_state)
            _block(reference_initial)
            reference_initial_solve_s = perf_counter() - ref_solve_t0
            ref_step_t0 = perf_counter()
            reference_state, reference_diag = rk4_step(reference_initial, static, solver_state=solver_state)
            _block((reference_state, reference_diag))
            reference_step_s = perf_counter() - ref_step_t0
            reference_s = perf_counter() - ref_t0
            print(
                f"[phi-step] full reference initial field solve elapsed: {reference_initial_solve_s:.6f}s",
                flush=True,
            )
            print(f"[phi-step] full reference RK4 step elapsed: {reference_step_s:.6f}s", flush=True)

        shard_reports = []
        all_ok = True
        for shard in shards:
            report: dict[str, Any] = {
                **asdict(shard),
                "f_shape": list(next_state.f[shard.start : shard.stop].shape),
                "phi_shape": list(next_state.phi[shard.start : shard.stop].shape),
                "finite": _state_slice_finite(next_state, shard.start, shard.stop),
            }
            if reference_state is not None:
                compare = _compare_state_slice(
                    next_state,
                    reference_state,
                    shard.start,
                    shard.stop,
                    atol=float(args.atol),
                    rtol=float(args.rtol),
                )
                report["reference"] = compare
                all_ok = all_ok and bool(compare["allclose"])
            all_ok = all_ok and bool(report["finite"])
            shard_reports.append(report)
            if args.print_shards:
                print(f"[phi-step]   shard report: {report}", flush=True)

        output = {
            "schema": "genejax.phi_shard_timestep_smoke.v1",
            "params": str(params_path),
            "mesh": str(mesh_path),
            "equilibrium": str(equilibrium_path),
            "sharded_restart_dir": str(args.sharded_restart_dir),
            "reference_restart": None if args.reference_restart is None else str(args.reference_restart),
            "device_backend_hint": device_backend_hint,
            "process": process_summary(),
            "distributed": None if distributed_config is None else asdict(distributed_config),
            "phi_partitions": phi_partitions,
            "n_levels": int(static.field_solver_arrays.get("gmg_n_levels", 1)),
            "setup_s": setup_s,
            "initial_field_solve_s": initial_solve_s,
            "step_s": step_s,
            "reference_s": reference_s,
            "reference_initial_field_solve_s": reference_initial_solve_s,
            "reference_step_s": reference_step_s,
            "initial_field_solve": solve_diagnostics_to_dict(initial_solve_diag),
            "step": step_diagnostics_to_dict(step_diag),
            "reference_step": None if reference_diag is None else step_diagnostics_to_dict(reference_diag),
            "shards": shard_reports,
            "allclose": all_ok,
        }
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(_json_safe(output), indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"[phi-step] wrote: {args.output}", flush=True)
        return 0 if all_ok else 1
    finally:
        if distributed_initialized:
            shutdown_jax_distributed(barrier_name="phi_shard_timestep_smoke_done")


def _configure_jax_platform_env(run) -> str:
    if not bool(run.gpu_offload.use_gpu_offload):
        return "cpu-or-default"
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
    return "cuda"


def _with_n_levels(context, n_levels: int | None):
    if n_levels is None:
        return context
    if int(n_levels) < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels}")
    return replace(
        context,
        run=replace(context.run, mesh=replace(context.run.mesh, n_levels=int(n_levels))),
    )


def _read_full_restart_state(path: Path) -> JaxState:
    import jax.numpy as jnp

    restart = read_restart_h5(path)
    f = np.stack(
        [np.asarray(item.distribution, dtype=np.float64) for item in restart.species],
        axis=1,
    )
    return JaxState(
        time=jnp.asarray(float(restart.time), dtype=jnp.float64),
        step_index=jnp.asarray(int(restart.step_index), dtype=jnp.int32),
        phi=jnp.asarray(restart.fields.phi, dtype=jnp.float64),
        apar=jnp.asarray(restart.fields.apar, dtype=jnp.float64),
        bpar=jnp.asarray(restart.fields.bpar, dtype=jnp.float64),
        f=jnp.asarray(f, dtype=jnp.float64),
    )


def _state_slice_finite(state: JaxState, start: int, stop: int) -> bool:
    import jax
    import jax.numpy as jnp

    @jax.jit
    def finite_check(f, phi, apar, bpar):
        return (
            jnp.all(jnp.isfinite(f))
            & jnp.all(jnp.isfinite(phi))
            & jnp.all(jnp.isfinite(apar))
            & jnp.all(jnp.isfinite(bpar))
        )

    finite = finite_check(
        state.f[start:stop],
        state.phi[start:stop],
        state.apar[start:stop],
        state.bpar[start:stop],
    )
    return bool(np.asarray(jax.device_get(finite)))


def _compare_state_slice(
    actual: JaxState,
    expected: JaxState,
    start: int,
    stop: int,
    *,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    reports = {
        "f": _compare_arrays(actual.f[start:stop], expected.f[start:stop], atol=atol, rtol=rtol),
        "phi": _compare_arrays(actual.phi[start:stop], expected.phi[start:stop], atol=atol, rtol=rtol),
        "apar": _compare_arrays(actual.apar[start:stop], expected.apar[start:stop], atol=atol, rtol=rtol),
        "bpar": _compare_arrays(actual.bpar[start:stop], expected.bpar[start:stop], atol=atol, rtol=rtol),
    }
    return {
        **reports,
        "allclose": bool(all(item["allclose"] for item in reports.values())),
    }


def _compare_arrays(actual, expected, *, atol: float, rtol: float) -> dict[str, Any]:
    actual_np = np.asarray(actual)
    expected_np = np.asarray(expected)
    diff = np.abs(actual_np - expected_np)
    denom = np.maximum(np.abs(expected_np), np.asarray(atol, dtype=expected_np.dtype))
    return {
        "max_abs": float(np.max(diff)) if diff.size else 0.0,
        "max_rel": float(np.max(diff / denom)) if diff.size else 0.0,
        "allclose": bool(np.allclose(actual_np, expected_np, atol=atol, rtol=rtol)),
    }


def _block(value) -> None:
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
    if hasattr(value, "_asdict"):
        for item in value:
            _block(item)


def _json_safe(value):
    if hasattr(value, "item") and not isinstance(value, (str, bytes)):
        try:
            return value.item()
        except ValueError:
            pass
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())
