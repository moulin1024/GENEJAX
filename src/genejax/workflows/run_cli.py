"""Run GeneJAX time stepping and write GENEX-style outputs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from netCDF4 import Dataset

from genejax.io.params import read_run_config
from genejax.io.state import FieldState, SimulationState, StaticContext
from genejax.workflows.context import build_static_context_from_ref

_DEFAULT_SPLINE_BACKEND = "parallax-numpy"
_DEFAULT_RK4_SUBSTEPS = 1
_DEFAULT_GMG_PRECONDITIONER_PRECISION = "fp32"
_DEFAULT_FIELD_SOLVE_DISTRIBUTION = "owner_broadcast"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "namelist",
        nargs="?",
        type=Path,
        help="GENEX-style namelist, usually params_in.txt in the case directory.",
    )
    parser.add_argument(
        "--sharded-restart-dir",
        type=Path,
        default=None,
        help=(
            "Precomputed sharded restart directory for checkpoint/audit starts. Required only when "
            "params_time_loop.start_from_checkpoint=.true.; analytic starts initialize in memory."
        ),
    )
    parser.add_argument(
        "--jax-distributed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Initialize JAX distributed for sharded runs from Slurm/GeneJAX environment variables.",
    )
    parser.add_argument("--coordinator-port", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to genejax_run next to the namelist. Pass . to write part_* in the case directory.",
    )
    parser.add_argument(
        "--field-solver",
        choices=("direct", "multigrid"),
        default="multigrid",
    )
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    params_path = _resolve_params_path(args)
    mesh_path = _resolve_mesh_path(args, params_path)
    equilibrium_path = _resolve_equilibrium_path(params_path)
    output_dir = _resolve_output_dir(args, params_path)
    summary_path = _resolve_summary_path(output_dir)

    run = read_run_config(params_path)
    n_timesteps = int(run.time_loop.n_timesteps)
    dt = float(run.time_loop.dt)
    scheme = str(run.time_loop.time_stepping_scheme).lower()
    if scheme != "rk4":
        raise SystemExit(f"unsupported time_stepping_scheme={scheme!r}; only rk4 is implemented")
    if n_timesteps < 0:
        raise SystemExit("params_time_loop.n_timesteps must be non-negative")
    device_backend = _configure_jax_platform_env_from_gpu_offload(run)
    return _run_runtime_sharded(
        args,
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        output_dir=output_dir,
        summary_path=summary_path,
        run=run,
        n_timesteps=n_timesteps,
        dt=dt,
        device_backend=device_backend,
        ohms_law_backend=str(args.field_solver),
    )


def _configure_jax_platform_env_from_gpu_offload(run) -> str:
    if not bool(run.gpu_offload.use_gpu_offload):
        return "cpu-or-default"
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
    return "cuda"


def _configure_jax_backend_from_gpu_offload(run) -> str:
    platform_hint = _configure_jax_platform_env_from_gpu_offload(run)
    if platform_hint != "cuda":
        return platform_hint
    try:
        import jax
    except Exception as exc:  # pragma: no cover - depends on local installation
        raise SystemExit(
            "params_gpu_offload.use_gpu_offload=.true. requires JAX with CUDA support, "
            f"but importing jax failed: {exc}"
        ) from exc

    try:
        backend = str(jax.default_backend())
        devices = tuple(jax.devices())
    except Exception as exc:  # pragma: no cover - depends on local installation
        raise SystemExit(
            "params_gpu_offload.use_gpu_offload=.true. requested CUDA, but JAX could not initialize "
            f"a GPU backend. Install CUDA JAX, for example: pip install -U 'jax[cuda12]'. Original error: {exc}"
        ) from exc

    platforms = {backend, *(str(getattr(device, "platform", "")) for device in devices)}
    if platforms.isdisjoint({"cuda", "gpu"}):
        raise SystemExit(
            "params_gpu_offload.use_gpu_offload=.true. but no JAX CUDA/GPU device is available. "
            f"Observed backend={backend!r}, devices={[str(device) for device in devices]!r}. "
            "Install CUDA JAX, for example: pip install -U 'jax[cuda12]', or set use_gpu_offload=.false."
        )
    return backend


def _run_runtime_sharded(
    args: argparse.Namespace,
    *,
    params_path: Path,
    mesh_path: Path,
    equilibrium_path: Path,
    output_dir: Path,
    summary_path: Path,
    run,
    n_timesteps: int,
    dt: float,
    device_backend: str,
    ohms_law_backend: str,
) -> int:
    sharding_config = _resolve_runtime_sharding_from_params(params_path)
    steps_diagnostics = int(run.time_loop.steps_diagnostics)
    steps_checkpoint = int(run.time_loop.steps_checkpoint)
    distributed_initialized = False
    distributed_config = None
    shutdown_jax_distributed = None
    if int(sharding_config.size) > 1 and bool(args.jax_distributed):
        from genejax.jax.distributed import (
            initialize_jax_distributed_from_environment,
            shutdown_jax_distributed,
        )

        distributed_config = initialize_jax_distributed_from_environment(coordinator_port=args.coordinator_port)
        distributed_initialized = True

    try:
        import jax

        from genejax.jax.distributed import (
            make_runtime_mesh,
            process_summary,
            validate_runtime_sharding_ready,
        )
        from genejax.jax.integrator import (
            make_sectioned_sharded_runner,
            make_solver_state,
            prepare_cached_coulomb_logarithm,
            solve_fields_for_state_sharded_spmd,
        )
        from genejax.jax.sharding import make_runtime_layout
        from genejax.workflows.jax_runtime import (
            build_jax_static_context,
            from_jax_state,
            make_runtime_sharded_initial_jax_state,
            make_sharded_initial_jax_state_from_context,
            solve_diagnostics_to_dict,
            step_diagnostics_to_dict,
        )

        process_index = int(jax.process_index())
        process_count = int(jax.process_count())
        is_primary = process_index == 0

        _run_primary_print(is_primary, "[run] starting GeneJAX runtime-sharded time loop")
        _run_primary_print(is_primary, f"[run] params: {params_path}")
        _run_primary_print(is_primary, f"[run] mesh: {mesh_path}")
        _run_primary_print(is_primary, f"[run] equilibrium: {equilibrium_path}")
        _run_primary_print(is_primary, f"[run] sharded restart dir: {args.sharded_restart_dir}")
        _run_primary_print(is_primary, f"[run] output dir: {output_dir}")
        _run_primary_print(is_primary, f"[run] dt: {dt}")
        _run_primary_print(is_primary, f"[run] n_timesteps: {n_timesteps}")
        _run_primary_print(is_primary, f"[run] steps_diagnostics: {steps_diagnostics}")
        _run_primary_print(is_primary, f"[run] steps_checkpoint: {steps_checkpoint}")
        _run_primary_print(is_primary, f"[run] device backend: {device_backend}")
        _run_primary_print(is_primary, f"[run] JAX backend: {jax.default_backend()}")
        _run_primary_print(is_primary, f"[run] process: {process_summary()}")
        if distributed_config is not None:
            _run_primary_print(is_primary, f"[run] distributed: {asdict(distributed_config)}")
        _run_primary_print(is_primary, f"[run] field solver: {args.field_solver}")
        _run_primary_print(is_primary, f"[run] Ohm solver: {ohms_law_backend}")
        _run_primary_print(is_primary, "[run] JIT mode: sectioned")

        _preflight_output_dir(output_dir, params_path=params_path)
        if is_primary:
            _prepare_output_dir(output_dir, params_path=params_path)
        _sync_global_run("genejax_run_runtime_sharded_output_ready")
        setup_t0 = perf_counter()
        context = build_static_context_from_ref(
            params_path=params_path,
            mesh_path=mesh_path,
            equilibrium_path=equilibrium_path,
            spline_backend=_spline_backend(args),
            rk4_substeps=_rk4_substeps(args),
        )
        static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
        runtime_mesh = make_runtime_mesh(sharding_config)
        runtime_layout = make_runtime_layout(sharding_config, runtime_mesh)
        start_from_checkpoint = bool(context.run.time_loop.start_from_checkpoint)
        if start_from_checkpoint:
            if args.sharded_restart_dir is None:
                raise SystemExit(
                    "params_time_loop.start_from_checkpoint=.true. requires --sharded-restart-dir for sharded runs"
                )
            initial_state_source = "sharded_restart"
            state = make_runtime_sharded_initial_jax_state(args.sharded_restart_dir, context, runtime_mesh)
        else:
            initial_state_source = "in_memory_initial_condition"
            state = make_sharded_initial_jax_state_from_context(context, runtime_mesh, sharding_config)
        validate_runtime_sharding_ready(state, sharding_config)
        cached_collog = prepare_cached_coulomb_logarithm(state, static, layout=runtime_layout)
        if cached_collog is not None:
            _block_jax(cached_collog)
        solver_state = make_solver_state(
            field_solver=str(args.field_solver),
            ohms_law_backend=ohms_law_backend,
            iterative_tol=float(args.iterative_tol),
            iterative_atol=_iterative_atol(context.run, float(args.iterative_tol)),
            iterative_maxiter=int(context.run.field_solve.maxiter),
            gmg_preconditioner_precision=_gmg_preconditioner_precision(args),
            field_solve_distribution=_field_solve_distribution(args),
            cached_collog=cached_collog,
        )
        runner = make_sectioned_sharded_runner(
            static,
            runtime_layout,
            solver_state=solver_state,
            block_between_sections=False,
        )
        setup_s = perf_counter() - setup_t0
        setup_timing = _aggregate_run_timing(setup_s)
        _run_primary_print(is_primary, f"[run] sharding: {sharding_config.to_parallelization_dict()}")
        _run_primary_print(is_primary, f"[run] start_from_checkpoint: {start_from_checkpoint}")
        _run_primary_print(is_primary, f"[run] initial state source: {initial_state_source}")
        _run_primary_print(is_primary, f"[run] addressable runtime shards per rank: {len(state.f.addressable_shards)}")
        _run_primary_print(
            is_primary,
            "[run] shapes: "
            f"f={tuple(int(x) for x in state.f.shape)} "
            f"phi={tuple(int(x) for x in state.phi.shape)} "
            f"local_f={tuple(int(x) for x in state.f.addressable_shards[0].data.shape)} "
            f"local_phi={tuple(int(x) for x in state.phi.addressable_shards[0].data.shape)}",
        )
        _run_primary_print(is_primary, f"[run] GMG config: {_run_gmg_config_report(static)}")
        _run_primary_print(is_primary, "[run] section static Ohm-b mode: split")

        _sync_global_run("genejax_run_runtime_initial_field_solve_compile_start")
        if is_primary:
            print("[run] compiling initial field solve", flush=True)
        initial_solve_compile_t0 = perf_counter()
        initial_field_solve = jax.jit(
            lambda state_arg: solve_fields_for_state_sharded_spmd(
                state_arg,
                static,
                solver_state,
                runtime_layout,
            )
        ).lower(state).compile()
        _sync_global_run("genejax_run_runtime_initial_field_solve_compile_done")
        initial_solve_compile_s = perf_counter() - initial_solve_compile_t0
        initial_solve_compile_timing = _aggregate_run_timing(initial_solve_compile_s)
        if is_primary:
            print(
                f"[run] initial field solve compile: max={initial_solve_compile_timing['max_s']:.6f}s "
                f"mean={initial_solve_compile_timing['mean_s']:.6f}s",
                flush=True,
            )

        _sync_global_run("genejax_run_runtime_initial_field_solve_execute_start")
        initial_solve_t0 = perf_counter()
        state, initial_solve_diag = initial_field_solve(state)
        _block_jax((state, initial_solve_diag))
        initial_solve_s = perf_counter() - initial_solve_t0
        initial_solve_timing = _aggregate_run_timing(initial_solve_s)
        if is_primary:
            print(
                f"[run] initial field solve execute: max={initial_solve_timing['max_s']:.6f}s "
                f"mean={initial_solve_timing['mean_s']:.6f}s",
                flush=True,
            )
        diagnostics_written = 0
        checkpoints_written = 0
        output_io_wall_time_s = 0.0
        output_t0 = perf_counter()
        initial_output_state = _materialize_runtime_state_for_output(state, context, from_jax_state=from_jax_state)
        if is_primary:
            _write_checkpoint(output_dir / "part_1" / "checkpoint_1.nc", initial_output_state, context)
            checkpoints_written += 1
            if steps_diagnostics > 0:
                _append_diagnostics(output_dir / "part_1", initial_output_state, context)
                diagnostics_written += 1
        _sync_global_run("genejax_run_runtime_initial_output_done")
        output_io_wall_time_s += perf_counter() - output_t0

        _sync_global_run("genejax_run_runtime_precompile_start")
        compile_t0 = perf_counter()
        runner.precompile(state, progress=_run_precompile_progress if is_primary else None)
        _sync_global_run("genejax_run_runtime_precompile_done")
        compile_s = perf_counter() - compile_t0
        compile_timing = _aggregate_run_timing(compile_s)
        if is_primary:
            print(
                f"[run] precompile: max={compile_timing['max_s']:.6f}s "
                f"mean={compile_timing['mean_s']:.6f}s",
                flush=True,
            )
        precompile_report = list(getattr(runner, "precompile_report", []))

        step_reports = []
        step_timing_reports = []
        timing_intervals = []
        time_loop_t0 = perf_counter()
        interval_start_step = int(np.asarray(state.step_index))
        interval_t0 = time_loop_t0
        interval_step_timings = []
        while int(np.asarray(state.step_index)) < int(n_timesteps):
            step = int(np.asarray(state.step_index)) + 1
            if is_primary:
                print(f"[run] sharded step {step}/{n_timesteps}: barrier start", flush=True)
            _sync_global_run(f"genejax_run_runtime_step_{step}_start")
            if is_primary:
                print(f"[run] sharded step {step}/{n_timesteps}: execute start", flush=True)
            step_t0 = perf_counter()
            state, diagnostics = runner(state, n_steps=1)
            if is_primary:
                print(f"[run] sharded step {step}/{n_timesteps}: execute returned; blocking outputs", flush=True)
            _block_jax((state, diagnostics))
            step_s = perf_counter() - step_t0
            step_timing = _aggregate_run_timing(step_s)
            step_timing_reports.append(step_timing)
            diag_dict = step_diagnostics_to_dict(diagnostics)
            current_step = int(np.asarray(state.step_index))
            wrote_diagnostics = bool(steps_diagnostics > 0 and current_step % steps_diagnostics == 0)
            wrote_checkpoint = bool(steps_checkpoint > 0 and current_step % steps_checkpoint == 0)
            output_io_s = 0.0
            if wrote_diagnostics or wrote_checkpoint:
                output_t0 = perf_counter()
                output_state = _materialize_runtime_state_for_output(state, context, from_jax_state=from_jax_state)
                if is_primary:
                    if wrote_diagnostics:
                        _append_diagnostics(_part_dir_for_step(output_dir, current_step, steps_checkpoint), output_state, context)
                        diagnostics_written += 1
                    if wrote_checkpoint:
                        _write_checkpoint(_checkpoint_path_for_step(output_dir, current_step, steps_checkpoint), output_state, context)
                        checkpoints_written += 1
                _sync_global_run(f"genejax_run_runtime_step_{current_step}_output_done")
                output_io_s = perf_counter() - output_t0
                output_io_wall_time_s += output_io_s
            step_reports.append(
                {
                    "step": int(current_step),
                    "time": float(np.asarray(state.time)),
                    "elapsed_s": float(step_s),
                    "timing": step_timing,
                    "output_io_s": float(output_io_s),
                    "wrote_diagnostics": wrote_diagnostics,
                    "wrote_checkpoint": wrote_checkpoint,
                    "diagnostics": diag_dict,
                    "solver_iterations": _solver_iteration_summary(diag_dict),
                }
            )
            interval_step_timings.append(step_timing)
            if is_primary:
                print(
                    f"[run] sharded step {step}/{n_timesteps}: "
                    f"max={step_timing['max_s']:.6f}s mean={step_timing['mean_s']:.6f}s "
                    f"rank0={step_timing['rank0_s']:.6f}s "
                    f"t={float(np.asarray(state.time)):.12g}",
                    flush=True,
                )
            if _ends_timing_interval(current_step, int(n_timesteps), steps_diagnostics):
                interval_wall_time_s = perf_counter() - interval_t0
                interval_steps = int(current_step - interval_start_step)
                interval_max_step_times = [float(item["max_s"]) for item in interval_step_timings]
                timing_intervals.append(
                    {
                        "start_step": int(interval_start_step),
                        "end_step": int(current_step),
                        "n_steps": int(interval_steps),
                        "end_time": float(np.asarray(state.time)),
                        "wall_time_s": float(interval_wall_time_s),
                        "advance_wall_time_per_step_s": float(np.mean(interval_max_step_times))
                        if interval_max_step_times
                        else 0.0,
                        "wall_time_per_step_s": float(interval_wall_time_s / interval_steps)
                        if interval_steps > 0
                        else 0.0,
                    }
                )
                interval_start_step = current_step
                interval_t0 = perf_counter()
                interval_step_timings = []
        time_loop_wall_time_s = perf_counter() - time_loop_t0
        time_loop_timing = _aggregate_run_timing(time_loop_wall_time_s)

        all_finite = _jax_state_finite(state)
        final_shards = _runtime_shard_report(state)
        all_finite = _aggregate_run_all_finite(all_finite)
        step_times = [float(item["max_s"]) for item in step_timing_reports]
        summary = {
            "schema": "genejax.workflows.run.runtime_sharded.v1",
            "params": str(params_path),
            "mesh": str(mesh_path),
            "equilibrium": str(equilibrium_path),
            "output_dir": str(output_dir),
            "sharded_restart_dir": None if args.sharded_restart_dir is None else str(args.sharded_restart_dir),
            "start_from_checkpoint": bool(start_from_checkpoint),
            "initial_state_source": str(initial_state_source),
            "device_backend": device_backend,
            "process_index": process_index,
            "process_count": process_count,
            "process": process_summary(),
            "distributed": None if distributed_config is None else asdict(distributed_config),
            "sharding": sharding_config.to_parallelization_dict(),
            "jit_mode": "sectioned",
            "section_static_ohm_b_mode": "split",
            "field_solver": str(args.field_solver),
            "ohms_law_backend": ohms_law_backend,
            "dt": float(dt),
            "n_timesteps": int(n_timesteps),
            "steps_diagnostics": int(steps_diagnostics),
            "steps_checkpoint": int(steps_checkpoint),
            "shapes": {
                "f": [int(x) for x in state.f.shape],
                "phi": [int(x) for x in state.phi.shape],
                "local_f": [int(x) for x in state.f.addressable_shards[0].data.shape],
                "local_phi": [int(x) for x in state.phi.addressable_shards[0].data.shape],
            },
            "gmg_config": _run_gmg_config_report(static),
            "final_step": int(np.asarray(state.step_index)),
            "final_time": float(np.asarray(state.time)),
            "diagnostics_written": int(diagnostics_written),
            "checkpoints_written": int(checkpoints_written),
            "setup_s": float(setup_s),
            "setup_timing": setup_timing,
            "initial_field_solve_s": float(initial_solve_s),
            "initial_field_solve_timing": initial_solve_timing,
            "initial_field_solve_compile_s": float(initial_solve_compile_s),
            "initial_field_solve_compile_timing": initial_solve_compile_timing,
            "initial_field_solve_execute_s": float(initial_solve_s),
            "initial_field_solve_execute_timing": initial_solve_timing,
            "precompile_s": float(compile_s),
            "precompile_timing": compile_timing,
            "precompile_report": precompile_report,
            "initial_field_solve": None if initial_solve_diag is None else solve_diagnostics_to_dict(initial_solve_diag),
            "timings_s": {
                "time_loop_wall": float(time_loop_timing["max_s"]),
                "rank0_time_loop_wall": float(time_loop_timing["rank0_s"]),
                "advance_wall_per_step_mean": float(np.mean(step_times)) if step_times else 0.0,
                "advance_wall_per_step_min": float(np.min(step_times)) if step_times else 0.0,
                "advance_wall_per_step_max": float(np.max(step_times)) if step_times else 0.0,
                "step_io_wall_total": float(output_io_wall_time_s),
                "step_io_wall_per_step_mean": float(output_io_wall_time_s / n_timesteps)
                if n_timesteps > 0
                else 0.0,
            },
            "time_loop_timing": time_loop_timing,
            "timing_intervals": timing_intervals,
            "step_timing_reports": step_timing_reports,
            "steps": step_reports,
            "shards": final_shards,
            "all_finite": bool(all_finite),
        }
        if is_primary:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(_json_safe(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"[run] wrote runtime-sharded summary {summary_path}", flush=True)
            print(
                f"[run] runtime-sharded done final_step={summary['final_step']} final_time={summary['final_time']:.12g} "
                f"mean_step_global_max={summary['timings_s']['advance_wall_per_step_mean']:.6f}s",
                flush=True,
            )
        return 0 if all_finite else 1
    finally:
        if distributed_initialized and shutdown_jax_distributed is not None:
            shutdown_jax_distributed(barrier_name="genejax_run_runtime_sharded_done")


def _sync_global_run(name: str) -> None:
    import jax

    if int(jax.process_count()) <= 1:
        return
    from jax.experimental import multihost_utils

    multihost_utils.sync_global_devices(name)


def _aggregate_run_timing(elapsed_s: float) -> dict[str, float | int]:
    local = float(elapsed_s)
    try:
        import jax

        process_count = int(jax.process_count())
        process_index = int(jax.process_index())
        if process_count <= 1:
            values = np.asarray([local], dtype=np.float64)
        else:
            from jax.experimental import multihost_utils

            values = np.asarray(
                multihost_utils.process_allgather(np.asarray([local], dtype=np.float64)),
                dtype=np.float64,
            ).reshape(-1)
    except Exception as exc:  # pragma: no cover - best-effort run timing aggregation
        return {
            "rank0_s": local,
            "local_s": local,
            "min_s": local,
            "max_s": local,
            "mean_s": local,
            "count": 1,
            "aggregation_error": repr(exc),
        }

    rank0_s = float(values[0]) if values.size else local
    local_s = float(values[process_index]) if values.size > process_index else local
    return {
        "rank0_s": rank0_s,
        "local_s": local_s,
        "min_s": float(values.min()) if values.size else local,
        "max_s": float(values.max()) if values.size else local,
        "mean_s": float(values.mean()) if values.size else local,
        "count": int(values.size),
    }


def _aggregate_run_all_finite(local_finite: bool) -> bool:
    local = 1 if bool(local_finite) else 0
    try:
        import jax

        if int(jax.process_count()) <= 1:
            return bool(local)
        from jax.experimental import multihost_utils

        values = np.asarray(multihost_utils.process_allgather(np.asarray([local], dtype=np.int32))).reshape(-1)
        return bool(np.all(values == 1))
    except Exception as exc:  # pragma: no cover - best-effort final status aggregation
        print(f"[run] finite status aggregation failed: {exc!r}", flush=True)
        return bool(local)


def _run_primary_print(is_primary: bool, message: str) -> None:
    if is_primary:
        print(message, flush=True)


def _run_gmg_config_report(static) -> dict[str, object]:
    levels = static.field_solver_arrays.get("gmg_hierarchy", ())
    return {
        "n_levels": int(static.field_solver_arrays.get("gmg_n_levels", 1)),
        "level_points": [int(level["n_points"]) for level in levels],
        "level_structured_shapes": [
            [
                int(level["structured"]["shape_i"]),
                int(level["structured"]["shape_j"]),
            ]
            for level in levels
            if "structured" in level
        ],
        "presweeps": int(static.field_solver_arrays.get("gmg_presweeps", 0)),
        "postsweeps": int(static.field_solver_arrays.get("gmg_postsweeps", 0)),
        "coarsest_sweeps": int(static.field_solver_arrays.get("gmg_coarsest_sweeps", 0)),
    }


def _runtime_shard_report(state) -> list[dict[str, object]]:
    return [
        {
            "index": _shard_index_report(shard.index, state.f.shape),
            "f_shape": [int(x) for x in shard.data.shape],
        }
        for shard in state.f.addressable_shards
    ]


def _materialize_runtime_state_for_output(state, context: StaticContext, *, from_jax_state):
    import jax
    import jax.numpy as jnp

    from genejax.jax.types import JaxState

    process_index = int(jax.process_index())
    if int(jax.process_count()) <= 1:
        return from_jax_state(state, context)

    materialized = JaxState(
        time=jnp.asarray(float(np.asarray(state.time)), dtype=jnp.float64),
        step_index=jnp.asarray(int(np.asarray(state.step_index)), dtype=jnp.int32),
        f=_runtime_output_array(state.f),
        phi=_runtime_output_array(state.phi),
        apar=_runtime_output_array(state.apar),
        bpar=_runtime_output_array(state.bpar),
    )
    if process_index != 0:
        return None
    return from_jax_state(materialized, context)


def _runtime_output_array(value):
    if bool(getattr(value, "is_fully_addressable", True)):
        return np.asarray(value)
    from jax.experimental import multihost_utils

    return np.asarray(multihost_utils.process_allgather(value, tiled=True))


def _shard_index_report(index, global_shape) -> list[list[int]]:
    return [
        list(_index_bounds(item, int(global_shape[axis])))
        for axis, item in enumerate(index)
    ]


def _index_bounds(item, size: int) -> tuple[int, int]:
    if isinstance(item, slice):
        start = 0 if item.start is None else int(item.start)
        stop = size if item.stop is None else int(item.stop)
        return start, stop
    value = int(item)
    return value, value + 1


def _block_jax(value) -> None:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
        return
    if isinstance(value, dict):
        for item in value.values():
            _block_jax(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _block_jax(item)
        return
    if hasattr(value, "_asdict"):
        for item in value:
            _block_jax(item)


def _jax_state_finite(state) -> bool:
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

    finite = finite_check(state.f, state.phi, state.apar, state.bpar)
    return bool(np.asarray(jax.device_get(finite)))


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


def _resolve_runtime_sharding_from_params(args_or_params_path, params_path: Path | None = None):
    from genejax.jax.sharding import RuntimeShardingConfig
    from genejax.workflows.build_restart.sharded import read_parallelization_config

    if params_path is None:
        params_path = Path(args_or_params_path)
    else:
        params_path = Path(params_path)
    parallel = read_parallelization_config(params_path)
    config = RuntimeShardingConfig.from_parallelization(parallel)
    try:
        config.require_supported_runtime()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if int(config.phi) <= 0:
        raise SystemExit(f"params_parallelization.n_procs_phi must be positive; got {config.phi}")
    return config


def _ends_timing_interval(step_index: int, n_timesteps: int, steps_diagnostics: int) -> bool:
    if step_index >= n_timesteps:
        return True
    if steps_diagnostics <= 0:
        return False
    return step_index % steps_diagnostics == 0


def _mesh_arg(args: argparse.Namespace) -> Path | None:
    value = getattr(args, "mesh", None)
    return None if value is None else Path(value)


def _spline_backend(args: argparse.Namespace) -> str:
    return str(getattr(args, "spline_backend", _DEFAULT_SPLINE_BACKEND))


def _rk4_substeps(args: argparse.Namespace) -> int:
    return int(getattr(args, "rk4_substeps", _DEFAULT_RK4_SUBSTEPS))


def _gmg_preconditioner_precision(args: argparse.Namespace) -> str:
    return str(getattr(args, "gmg_preconditioner_precision", _DEFAULT_GMG_PRECONDITIONER_PRECISION))


def _field_solve_distribution(args: argparse.Namespace) -> str:
    return str(getattr(args, "field_solve_distribution", _DEFAULT_FIELD_SOLVE_DISTRIBUTION))


def _run_precompile_progress(event: str, name: str, index: int, total: int) -> None:
    if total:
        print(f"[run] precompile {event}: {name} {index}/{total}", flush=True)
        return
    print(f"[run] precompile {event}: {name}", flush=True)


def _iterative_atol(run, iterative_tol: float) -> float:
    return float(iterative_tol) * float(run.field_solve.restol_zero)


def _solver_iteration_summary(diagnostics: dict[str, object]) -> dict[str, int]:
    stages = diagnostics.get("stages", [])
    field_values = []
    ohm_values = []
    if isinstance(stages, list):
        for stage in stages:
            if not isinstance(stage, dict):
                continue
            field = stage.get("field_solve", {})
            ohm = stage.get("ohms_law", {})
            if isinstance(field, dict) and "iterations" in field:
                field_values.append(_max_iteration_value(field["iterations"]))
            if isinstance(ohm, dict) and "iterations" in ohm:
                ohm_values.append(_max_iteration_value(ohm["iterations"]))
    final = diagnostics.get("final_field_solve", {})
    if isinstance(final, dict) and "iterations" in final:
        field_values.append(_max_iteration_value(final["iterations"]))
    return {
        "field_max": max(field_values, default=0),
        "ohm_max": max(ohm_values, default=0),
    }


def _max_iteration_value(value: object) -> int:
    arr = np.asarray(value)
    if arr.size == 0:
        return 0
    return int(np.max(arr))


def _write_checkpoint(path: Path, state: SimulationState, context: StaticContext) -> None:
    n_mesh = int(np.asarray(state.fields.phi).shape[-1])
    n_phi = int(context.run.mesh.n_points_phi)
    n_vp = int(context.run.mesh.n_points_vp)
    n_mu = int(context.run.mesh.n_points_mu)
    n_sp = len(state.species)
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w") as ds:
        ds.createDimension("dim_time", 1)
        ds.createDimension("dim_RZ", n_mesh)
        ds.createDimension("dim_phi", n_phi)
        ds.createDimension("dim_vp", n_vp)
        ds.createDimension("dim_mu", n_mu)
        ds.createDimension("dim_sp", n_sp)
        ds.createDimension("dim_bound", 5)
        ds.createVariable("lb_stripped", "i4", ("dim_bound",))[:] = np.asarray([1, 1, 1, 1, 1], dtype=np.int32)
        ds.createVariable("ub_stripped", "i4", ("dim_bound",))[:] = np.asarray([n_mesh, n_phi, n_vp, n_mu, n_sp], dtype=np.int32)
        ds.createVariable("time", "f8", ("dim_time",))[:] = np.asarray([state.time], dtype=np.float64)
        dist = ds.createVariable(
            "dist_func",
            "f8",
            ("dim_time", "dim_sp", "dim_mu", "dim_vp", "dim_phi", "dim_RZ"),
        )
        stacked = np.stack(
            [np.asarray(item.distribution, dtype=np.float64).transpose(3, 2, 0, 1) for item in state.species],
            axis=0,
        )
        dist[0, :, :, :, :, :] = stacked


def _append_diagnostics(part_dir: Path, state: SimulationState, context: StaticContext) -> None:
    part_dir.mkdir(parents=True, exist_ok=True)
    _append_em_fields(part_dir / "em_fields.nc", state, context)
    _append_time_only(part_dir / "mom_0d.nc", state)
    _append_time_only(part_dir / "mom_2d.nc", state, n_mesh=int(np.asarray(state.fields.phi).shape[-1]), n_phi=int(context.run.mesh.n_points_phi))


def _append_em_fields(path: Path, state: SimulationState, context: StaticContext) -> None:
    n_mesh = int(np.asarray(state.fields.phi).shape[-1])
    n_phi = int(context.run.mesh.n_points_phi)
    create = not path.exists()
    with Dataset(path, "w" if create else "a") as ds:
        if create:
            ds.createDimension("dim_time", None)
            ds.createDimension("dim_RZ", n_mesh)
            ds.createDimension("dim_phi", n_phi)
            ds.createVariable("time", "f8", ("dim_time",))
            ds.createVariable("es_pot", "f8", ("dim_time", "dim_phi", "dim_RZ"))
            ds.createVariable("A_par", "f8", ("dim_time", "dim_phi", "dim_RZ"))
            if bool(context.run.gyrokinetic_system.with_bpar):
                ds.createVariable("B_par", "f8", ("dim_time", "dim_phi", "dim_RZ"))
        index = len(ds.dimensions["dim_time"])
        ds["time"][index] = float(state.time)
        ds["es_pot"][index, :, :] = np.asarray(state.fields.phi, dtype=np.float64)
        ds["A_par"][index, :, :] = np.asarray(state.fields.apar, dtype=np.float64)
        if "B_par" in ds.variables:
            ds["B_par"][index, :, :] = np.asarray(state.fields.bpar, dtype=np.float64)


def _append_time_only(path: Path, state: SimulationState, *, n_mesh: int | None = None, n_phi: int | None = None) -> None:
    create = not path.exists()
    with Dataset(path, "w" if create else "a") as ds:
        if create:
            ds.createDimension("dim_time", None)
            if n_mesh is not None:
                ds.createDimension("dim_RZ", int(n_mesh))
            if n_phi is not None:
                ds.createDimension("dim_phi", int(n_phi))
            ds.createVariable("time", "f8", ("dim_time",))
        index = len(ds.dimensions["dim_time"])
        ds["time"][index] = float(state.time)


def _part_dir_for_step(output_dir: Path, step_index: int, steps_checkpoint: int) -> Path:
    if steps_checkpoint <= 0:
        return output_dir / "part_2"
    part_index = ((int(step_index) - 1) // int(steps_checkpoint)) + 2
    return output_dir / f"part_{part_index}"


def _checkpoint_path_for_step(output_dir: Path, step_index: int, steps_checkpoint: int) -> Path:
    if steps_checkpoint <= 0:
        return output_dir / "part_2" / "checkpoint_1.nc"
    part_index = (int(step_index) // int(steps_checkpoint)) + 1
    return output_dir / f"part_{part_index}" / "checkpoint_1.nc"


def _resolve_params_path(args: argparse.Namespace) -> Path:
    path = args.namelist
    if path is None:
        path = Path("params_in.txt")
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"namelist not found: {path}")
    return path


def _resolve_mesh_path(args: argparse.Namespace, params_path: Path) -> Path:
    mesh_arg = _mesh_arg(args)
    if mesh_arg is None:
        path = params_path.parent / "mesh.nc"
    else:
        path = mesh_arg
    if mesh_arg is not None and not path.is_absolute():
        path = params_path.parent / path
    if not path.exists():
        raise SystemExit(f"mesh file not found: {path}. Run genejax.mesh first.")
    return path


def _resolve_equilibrium_path(args_or_params_path, params_path: Path | None = None) -> Path:
    equilibrium_arg = None
    if params_path is None:
        params_path = Path(args_or_params_path)
    else:
        equilibrium_arg = getattr(args_or_params_path, "equilibrium", None)
        params_path = Path(params_path)
    run = read_run_config(params_path)
    if equilibrium_arg is None:
        path = Path(run.numerical_equilibrium.path_to_netcdf)
        if not path.is_absolute():
            path = params_path.parent / path
        if path.is_dir() and run.numerical_equilibrium.equilibrium_case:
            path = path / f"{run.numerical_equilibrium.equilibrium_case}.nc"
        if path.suffix == "" and run.numerical_equilibrium.equilibrium_case and not path.exists():
            path = path.with_suffix(".nc")
    else:
        path = Path(equilibrium_arg)
        if not path.is_absolute():
            path = params_path.parent / path
    if not path.exists():
        raise SystemExit(
            "equilibrium file not found: "
            f"{path}. Set equi_numerical_params.path_to_netcdf in the namelist."
        )
    return path


def _resolve_output_dir(args: argparse.Namespace, params_path: Path) -> Path:
    if args.output_dir is None:
        return params_path.parent / "genejax_run"
    path = Path(args.output_dir)
    if not path.is_absolute():
        path = params_path.parent / path
    return path


def _resolve_summary_path(output_dir: Path) -> Path:
    return output_dir / "genejax_run_summary.json"


def _preflight_output_dir(output_dir: Path, *, params_path: Path) -> None:
    if not output_dir.exists() or not any(output_dir.iterdir()):
        return
    if output_dir.resolve() == params_path.parent.resolve():
        raise SystemExit("refusing to replace the case directory itself; choose a dedicated --output-dir.")


def _prepare_output_dir(output_dir: Path, *, params_path: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        if output_dir.resolve() == params_path.parent.resolve():
            raise SystemExit("refusing to replace the case directory itself; choose a dedicated --output-dir.")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
