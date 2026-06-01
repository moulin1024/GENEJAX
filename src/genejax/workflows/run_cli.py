"""Run GeneJAX time stepping and write GENEX-style outputs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
from netCDF4 import Dataset

from genejax.io.params import read_run_config
from genejax.io.restart import read_restart_h5
from genejax.io.state import FieldState, SimulationState, StaticContext
from genejax.workflows.context import build_static_context_from_ref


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
    parser.add_argument(
        "--equilibrium",
        type=Path,
        default=None,
        help="Defaults to equi_numerical_params.path_to_netcdf from the namelist.",
    )
    parser.add_argument(
        "--input-restart",
        type=Path,
        default=None,
        help="Optional GeneJAX restart_initial.h5 input. If omitted, initialize from the namelist.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to genejax_run next to the namelist. Pass . to write part_* in the case directory.",
    )
    parser.add_argument("--n-timesteps", type=int, default=None, help="Override params_time_loop.n_timesteps.")
    parser.add_argument("--dt", type=float, default=None, help="Override params_time_loop.dt.")
    parser.add_argument(
        "--initial-perturbation",
        choices=("params", "none", "deterministic_noise"),
        default="params",
        help="'params' keeps the namelist semantics; other values override GeneJAX initialization.",
    )
    parser.add_argument("--spline-backend", choices=("scipy", "parallax-numpy"), default="parallax-numpy")
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument(
        "--field-solver",
        choices=("jax_direct", "jax_gmg", "jax_gmg_structured"),
        default="jax_gmg_structured",
    )
    parser.add_argument(
        "--ohms-law-backend",
        choices=("jax_direct", "jax_gmg", "jax_gmg_structured"),
        default=None,
    )
    parser.add_argument(
        "--jit-mode",
        choices=("fused", "stage-fused", "stage-fused-lowmem", "sectioned"),
        default="stage-fused-lowmem",
        help=(
            "JIT execution policy. stage-fused-lowmem is the production default; "
            "fused, stage-fused, and sectioned are archived diagnostic modes."
        ),
    )
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    parser.add_argument("--iterative-atol", type=float, default=1.0e-12)
    parser.add_argument("--iterative-maxiter", type=int, default=15)
    parser.add_argument("--gmg-preconditioner-precision", choices=("fp64", "fp32"), default="fp32")
    parser.add_argument("--gmg-presweeps", type=int, default=None)
    parser.add_argument("--gmg-postsweeps", type=int, default=None)
    parser.add_argument("--gmg-coarsest-sweeps", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing GeneJAX run output directory.")
    parser.add_argument("--summary", type=Path, default=None, help="Defaults to genejax_run_summary.json in the output dir.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    params_path = _resolve_params_path(args)
    mesh_path = _resolve_mesh_path(args, params_path)
    equilibrium_path = _resolve_equilibrium_path(args, params_path)
    output_dir = _resolve_output_dir(args, params_path)
    summary_path = _resolve_summary_path(args, output_dir)

    run = read_run_config(params_path)
    n_timesteps = int(args.n_timesteps if args.n_timesteps is not None else run.time_loop.n_timesteps)
    dt = float(args.dt if args.dt is not None else run.time_loop.dt)
    steps_diagnostics = int(run.time_loop.steps_diagnostics)
    steps_checkpoint = int(run.time_loop.steps_checkpoint)
    scheme = str(run.time_loop.time_stepping_scheme).lower()
    if scheme != "rk4":
        raise SystemExit(f"unsupported time_stepping_scheme={scheme!r}; only rk4 is implemented")
    if n_timesteps < 0:
        raise SystemExit("--n-timesteps must be non-negative")
    device_backend = _configure_jax_backend_from_gpu_offload(run)

    print("[run] starting GeneJAX time loop", flush=True)
    print(f"[run] params: {params_path}", flush=True)
    print(f"[run] mesh: {mesh_path}", flush=True)
    print(f"[run] equilibrium: {equilibrium_path}", flush=True)
    print(f"[run] output dir: {output_dir}", flush=True)
    print(f"[run] dt: {dt}", flush=True)
    print(f"[run] n_timesteps: {n_timesteps}", flush=True)
    print(f"[run] steps_diagnostics: {steps_diagnostics}", flush=True)
    print(f"[run] steps_checkpoint: {steps_checkpoint}", flush=True)
    print(f"[run] device backend: {device_backend}", flush=True)
    ohms_law_backend = str(args.ohms_law_backend or args.field_solver)
    print(f"[run] field solver: {args.field_solver}", flush=True)
    print(f"[run] Ohm solver: {ohms_law_backend}", flush=True)

    _prepare_output_dir(output_dir, params_path=params_path, overwrite=bool(args.overwrite))
    context, state = _initial_context_and_state(
        args,
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
    )
    if dt != float(context.run.time_loop.dt):
        context = replace(
            context,
            run=replace(context.run, time_loop=replace(context.run.time_loop, dt=dt)),
        )
    if n_timesteps != int(context.run.time_loop.n_timesteps):
        context = replace(
            context,
            run=replace(context.run, time_loop=replace(context.run.time_loop, n_timesteps=n_timesteps)),
        )

    diagnostics_written = 0
    checkpoints_written = 0

    _write_checkpoint(output_dir / "part_1" / "checkpoint_1.nc", state, context)
    checkpoints_written += 1
    if steps_diagnostics > 0:
        _append_diagnostics(output_dir / "part_1", state, context)
        diagnostics_written += 1

    step_reports: list[dict[str, Any]] = []
    timing_intervals: list[dict[str, Any]] = []
    total_advance_wall_time_s = 0.0
    total_compile_wall_time_s = 0.0
    total_step_io_wall_time_s = 0.0
    time_loop_t0 = perf_counter()
    interval_start_step = int(state.step_index)
    interval_t0 = time_loop_t0
    interval_advance_wall_time_s = 0.0
    interval_compile_wall_time_s = 0.0
    interval_io_wall_time_s = 0.0
    while int(state.step_index) < n_timesteps:
        start_step = int(state.step_index)
        target_step = _next_output_step(
            current_step=start_step,
            final_step=n_timesteps,
            steps_diagnostics=steps_diagnostics,
            steps_checkpoint=steps_checkpoint,
        )
        advance_steps = target_step - start_step
        if advance_steps <= 0:
            raise RuntimeError(
                f"internal error: non-positive advance interval from step {start_step} "
                f"towards final step {n_timesteps}"
            )
        advance_t0 = perf_counter()
        state, interval_diagnostics, compile_wall_time_s = _advance_interval(
            state,
            context,
            n_steps=advance_steps,
            field_solver=str(args.field_solver),
            ohms_law_backend=ohms_law_backend,
            iterative_tol=float(args.iterative_tol),
            iterative_atol=float(args.iterative_atol),
            iterative_maxiter=int(args.iterative_maxiter),
            gmg_preconditioner_precision=str(args.gmg_preconditioner_precision),
            gmg_presweeps=args.gmg_presweeps,
            gmg_postsweeps=args.gmg_postsweeps,
            gmg_coarsest_sweeps=args.gmg_coarsest_sweeps,
            jit_mode=str(args.jit_mode),
            materialize_full_state=bool(steps_checkpoint > 0 and target_step % steps_checkpoint == 0),
        )
        advance_wall_time_s = perf_counter() - advance_t0
        total_advance_wall_time_s += advance_wall_time_s
        total_compile_wall_time_s += compile_wall_time_s
        interval_advance_wall_time_s += advance_wall_time_s
        interval_compile_wall_time_s += compile_wall_time_s
        step_index = int(state.step_index)
        io_t0 = perf_counter()
        wrote_diagnostics = False
        wrote_checkpoint = False
        if steps_diagnostics > 0 and step_index % steps_diagnostics == 0:
            _append_diagnostics(_part_dir_for_step(output_dir, step_index, steps_checkpoint), state, context)
            diagnostics_written += 1
            wrote_diagnostics = True
        if steps_checkpoint > 0 and step_index % steps_checkpoint == 0:
            _write_checkpoint(_checkpoint_path_for_step(output_dir, step_index, steps_checkpoint), state, context)
            checkpoints_written += 1
            wrote_checkpoint = True
        io_wall_time_s = perf_counter() - io_t0
        total_step_io_wall_time_s += io_wall_time_s
        interval_io_wall_time_s += io_wall_time_s
        for offset, diagnostics in enumerate(interval_diagnostics, start=1):
            report_step = start_step + offset
            report_time = float(state.time) - float(dt) * float(step_index - report_step)
            step_reports.append(
                {
                    "step": int(report_step),
                    "time": float(report_time),
                    "wrote_diagnostics": bool(wrote_diagnostics and report_step == step_index),
                    "wrote_checkpoint": bool(wrote_checkpoint and report_step == step_index),
                    "diagnostics_keys": sorted(diagnostics.keys()),
                    "solver_iterations": _solver_iteration_summary(diagnostics),
                }
            )
        if _ends_timing_interval(step_index, n_timesteps, steps_diagnostics):
            interval_wall_time_s = perf_counter() - interval_t0
            interval_steps = int(step_index - interval_start_step)
            net_advance_s = interval_advance_wall_time_s - interval_compile_wall_time_s
            net_wall_s = interval_wall_time_s - interval_compile_wall_time_s
            advance_mean = net_advance_s / interval_steps if interval_steps > 0 else 0.0
            wall_mean = net_wall_s / interval_steps if interval_steps > 0 else 0.0
            compile_msg = f" compile={interval_compile_wall_time_s:.3f}s" if interval_compile_wall_time_s > 0 else ""
            timing_intervals.append(
                {
                    "start_step": int(interval_start_step),
                    "end_step": int(step_index),
                    "n_steps": int(interval_steps),
                    "end_time": float(state.time),
                    "wall_time_s": float(interval_wall_time_s),
                    "advance_wall_time_s": float(interval_advance_wall_time_s),
                    "compile_wall_time_s": float(interval_compile_wall_time_s),
                    "io_wall_time_s": float(interval_io_wall_time_s),
                    "advance_wall_time_per_step_s": float(advance_mean),
                    "wall_time_per_step_s": float(wall_mean),
                }
            )
            print(
                f"[run] completed steps {interval_start_step + 1}-{step_index}/{n_timesteps} "
                f"t={state.time:.12g} avg_step={wall_mean:.3f}s "
                f"avg_advance={advance_mean:.3f}s{compile_msg} interval={interval_wall_time_s:.3f}s",
                flush=True,
            )
            interval_start_step = step_index
            interval_t0 = perf_counter()
            interval_advance_wall_time_s = 0.0
            interval_compile_wall_time_s = 0.0
            interval_io_wall_time_s = 0.0
    time_loop_wall_time_s = perf_counter() - time_loop_t0

    summary = {
        "schema": "genejax.workflows.run.v1",
        "params": str(params_path),
        "mesh": str(mesh_path),
        "equilibrium": str(equilibrium_path),
        "output_dir": str(output_dir),
        "dt": dt,
        "n_timesteps": n_timesteps,
        "steps_diagnostics": steps_diagnostics,
        "steps_checkpoint": steps_checkpoint,
        "device_backend": device_backend,
        "use_gpu_offload": bool(run.gpu_offload.use_gpu_offload),
        "field_solver": str(args.field_solver),
        "ohms_law_backend": ohms_law_backend,
        "jax_mesh_layout": _jax_mesh_layout(str(args.field_solver), ohms_law_backend),
        "structured_layout": _structured_layout_report(context),
        "iterative_tol": float(args.iterative_tol),
        "iterative_atol": float(args.iterative_atol),
        "iterative_maxiter": int(args.iterative_maxiter),
        "gmg_preconditioner_precision": str(args.gmg_preconditioner_precision),
        "gmg_presweeps": args.gmg_presweeps,
        "gmg_postsweeps": args.gmg_postsweeps,
        "gmg_coarsest_sweeps": args.gmg_coarsest_sweeps,
        "jit_mode": str(args.jit_mode),
        "final_step": int(state.step_index),
        "final_time": float(state.time),
        "diagnostics_written": diagnostics_written,
        "checkpoints_written": checkpoints_written,
        "timings_s": {
            "time_loop_wall": float(time_loop_wall_time_s),
            "advance_wall_total": float(total_advance_wall_time_s),
            "compile_wall_total": float(total_compile_wall_time_s),
            "step_io_wall_total": float(total_step_io_wall_time_s),
            "advance_wall_per_step_mean": float(
                (total_advance_wall_time_s - total_compile_wall_time_s) / n_timesteps
            )
            if n_timesteps > 0
            else 0.0,
            "step_io_wall_per_step_mean": float(total_step_io_wall_time_s / n_timesteps)
            if n_timesteps > 0
            else 0.0,
        },
        "timing_intervals": timing_intervals,
        "steps": step_reports,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[run] wrote summary {summary_path}", flush=True)
    net_advance_total_s = total_advance_wall_time_s - total_compile_wall_time_s
    compile_summary = f" compile_total={total_compile_wall_time_s:.3f}s" if total_compile_wall_time_s > 0 else ""
    print(
        f"[run] done final_step={state.step_index} final_time={state.time:.12g} "
        f"diagnostics={diagnostics_written} checkpoints={checkpoints_written} "
        f"advance_total={net_advance_total_s:.3f}s{compile_summary} io_total={total_step_io_wall_time_s:.3f}s",
        flush=True,
    )
    return 0


def _configure_jax_backend_from_gpu_offload(run) -> str:
    if not bool(run.gpu_offload.use_gpu_offload):
        os.environ.setdefault("JAX_PLATFORMS", "cpu")
        return "cpu"
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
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


def _ends_timing_interval(step_index: int, n_timesteps: int, steps_diagnostics: int) -> bool:
    if step_index >= n_timesteps:
        return True
    if steps_diagnostics <= 0:
        return False
    return step_index % steps_diagnostics == 0


def _next_output_step(
    *,
    current_step: int,
    final_step: int,
    steps_diagnostics: int,
    steps_checkpoint: int,
) -> int:
    """Return the next step where host-side output or finalization is required."""

    candidates = [int(final_step)]
    if steps_diagnostics > 0:
        candidates.append(((int(current_step) // int(steps_diagnostics)) + 1) * int(steps_diagnostics))
    if steps_checkpoint > 0:
        candidates.append(((int(current_step) // int(steps_checkpoint)) + 1) * int(steps_checkpoint))
    return min(step for step in candidates if step > int(current_step))


def _initial_context_and_state(
    args: argparse.Namespace,
    *,
    params_path: Path,
    mesh_path: Path,
    equilibrium_path: Path,
) -> tuple[StaticContext, SimulationState]:
    if args.input_restart is not None:
        context = build_static_context_from_ref(
            params_path=params_path,
            mesh_path=mesh_path,
            equilibrium_path=equilibrium_path,
            spline_backend=args.spline_backend,
            rk4_substeps=args.rk4_substeps,
        )
        return context, read_restart_h5(args.input_restart)
    from genejax.workflows.runtime_pipeline import initialize_simulation

    initial_perturbation_override = None if args.initial_perturbation == "params" else args.initial_perturbation
    context, state = initialize_simulation(
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        spline_backend=args.spline_backend,
        rk4_substeps=args.rk4_substeps,
        solve_initial_fields=False,
        initial_perturbation_override=initial_perturbation_override,
    )
    return context, _solve_initial_fields(
        state,
        context,
        field_solver=str(args.field_solver),
        iterative_tol=float(args.iterative_tol),
        iterative_atol=float(args.iterative_atol),
        iterative_maxiter=int(args.iterative_maxiter),
        gmg_preconditioner_precision=str(args.gmg_preconditioner_precision),
    )


def _solve_initial_fields(
    state: SimulationState,
    context: StaticContext,
    *,
    field_solver: str,
    iterative_tol: float,
    iterative_atol: float,
    iterative_maxiter: int,
    gmg_preconditioner_precision: str,
) -> SimulationState:
    from genejax.jax.integrator import make_solver_state, solve_fields_for_state
    from genejax.workflows.jax_runtime import build_jax_static_context, from_jax_state, to_jax_state

    static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
    solver_state = make_solver_state(
        field_solver=field_solver,
        ohms_law_backend=field_solver,
        iterative_tol=float(iterative_tol),
        iterative_atol=float(iterative_atol),
        iterative_maxiter=int(iterative_maxiter),
        gmg_preconditioner_precision=str(gmg_preconditioner_precision),
    )
    solved, _diagnostics = solve_fields_for_state(
        to_jax_state(state, context, field_layout=_jax_mesh_layout(field_solver, field_solver)),
        static,
        solver_state,
    )
    return from_jax_state(solved, context)


def _advance_interval(
    state: SimulationState,
    context: StaticContext,
    *,
    n_steps: int,
    field_solver: str,
    ohms_law_backend: str,
    iterative_tol: float,
    iterative_atol: float,
    iterative_maxiter: int,
    gmg_preconditioner_precision: str,
    gmg_presweeps: int | None,
    gmg_postsweeps: int | None,
    gmg_coarsest_sweeps: int | None,
    jit_mode: str,
    materialize_full_state: bool,
) -> tuple[SimulationState, list[dict[str, object]], float]:
    from genejax.jax.operators import collision_moments, coulomb_logarithm
    from genejax.jax.integrator import (
        compile_production_runner,
        make_stage_fused_runner,
        make_solver_state,
        run_steps_sectioned,
    )
    from genejax.workflows.jax_runtime import build_jax_static_context, from_jax_state, to_jax_state
    from genejax.workflows.jax_runtime.diagnostics import scan_diagnostics_to_dict_list

    n_steps = int(n_steps)
    if n_steps <= 0:
        raise ValueError(f"n_steps must be positive, got {n_steps}")

    cache = context.metadata.setdefault("_genejax_run_cache", {})
    static = cache.get("jax_static_context")
    if static is None:
        static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
        _override_gmg_sweeps(
            static,
            gmg_presweeps=gmg_presweeps,
            gmg_postsweeps=gmg_postsweeps,
            gmg_coarsest_sweeps=gmg_coarsest_sweeps,
        )
        cache["jax_static_context"] = static
    jax_state = cache.get("jax_state")
    if jax_state is None:
        jax_state = to_jax_state(
            state,
            context,
            field_layout=_jax_mesh_layout(field_solver, ohms_law_backend),
        )
        cache["jax_state"] = jax_state
    else:
        try:
            cached_step = int(np.asarray(jax_state.step_index))
        except Exception:
            cached_step = int(state.step_index)
        if cached_step != int(state.step_index):
            jax_state = to_jax_state(
                state,
                context,
                field_layout=_jax_mesh_layout(field_solver, ohms_law_backend),
            )
            cache["jax_state"] = jax_state
    cached_collog = cache.get("cached_collog")
    if cached_collog is None and int(static.config.coll_type_id) == 1:
        cached_collog = coulomb_logarithm(collision_moments(jax_state.f, static), static)
        cache["cached_collog"] = cached_collog
    solver_state = make_solver_state(
        field_solver=field_solver,
        ohms_law_backend=ohms_law_backend,
        iterative_tol=float(iterative_tol),
        iterative_atol=float(iterative_atol),
        iterative_maxiter=int(iterative_maxiter),
        gmg_preconditioner_precision=str(gmg_preconditioner_precision),
        cached_collog=cached_collog,
    )
    if str(jit_mode) == "sectioned":
        next_jax_state, diagnostics = run_steps_sectioned(
            jax_state,
            static,
            solver_state=solver_state,
            n_steps=n_steps,
        )
        cache["jax_state"] = next_jax_state
        if materialize_full_state:
            host_state = from_jax_state(next_jax_state, context)
        else:
            host_state = _fields_only_host_state(next_jax_state, state, context)
        return host_state, scan_diagnostics_to_dict_list(diagnostics), 0.0
    if str(jit_mode) in {"stage-fused", "stage-fused-lowmem"}:
        runner_key = (
            str(field_solver),
            str(ohms_law_backend),
            float(iterative_tol),
            float(iterative_atol),
            int(iterative_maxiter),
            str(gmg_preconditioner_precision),
            int(gmg_presweeps) if gmg_presweeps is not None else None,
            int(gmg_postsweeps) if gmg_postsweeps is not None else None,
            int(gmg_coarsest_sweeps) if gmg_coarsest_sweeps is not None else None,
            str(jit_mode),
        )
        runner_cache = cache.setdefault("stage_fused_runners", {})
        runner = runner_cache.get(runner_key)
        compile_wall_time_s = 0.0
        if runner is None:
            print("[run] compiling kernels...", flush=True)
            compile_t0 = perf_counter()
            runner = make_stage_fused_runner(
                static,
                solver_state=solver_state,
                split_accumulate=str(jit_mode) == "stage-fused-lowmem",
            )
            runner.precompile(jax_state)
            compile_wall_time_s = perf_counter() - compile_t0
            print(f"[run] compiled kernels in {compile_wall_time_s:.3f}s", flush=True)
            runner_cache[runner_key] = runner
        next_jax_state, diagnostics = runner(jax_state, n_steps=n_steps)
        cache["jax_state"] = next_jax_state
        if materialize_full_state:
            host_state = from_jax_state(next_jax_state, context)
        else:
            host_state = _fields_only_host_state(next_jax_state, state, context)
        return host_state, scan_diagnostics_to_dict_list(diagnostics), compile_wall_time_s
    if str(jit_mode) != "fused":
        raise ValueError(f"unsupported jit_mode={jit_mode!r}")
    runner_key = (
        str(field_solver),
        str(ohms_law_backend),
        int(n_steps),
        float(iterative_tol),
        float(iterative_atol),
        int(iterative_maxiter),
        str(gmg_preconditioner_precision),
        int(gmg_presweeps) if gmg_presweeps is not None else None,
        int(gmg_postsweeps) if gmg_postsweeps is not None else None,
        int(gmg_coarsest_sweeps) if gmg_coarsest_sweeps is not None else None,
        str(jit_mode),
    )
    runner_cache = cache.setdefault("compiled_interval_runners", {})
    runner = runner_cache.get(runner_key)
    compile_wall_time_s = 0.0
    if runner is None:
        print("[run] compiling kernels...", flush=True)
        compile_t0 = perf_counter()
        runner = compile_production_runner(
            jax_state,
            static,
            solver_state=solver_state,
            n_steps=n_steps,
            donate_state=True,
        )
        compile_wall_time_s = perf_counter() - compile_t0
        print(f"[run] compiled kernels in {compile_wall_time_s:.3f}s", flush=True)
        runner_cache[runner_key] = runner
    next_jax_state, diagnostics = runner(jax_state)
    cache["jax_state"] = next_jax_state
    if materialize_full_state:
        host_state = from_jax_state(next_jax_state, context)
    else:
        host_state = _fields_only_host_state(next_jax_state, state, context)
    return host_state, scan_diagnostics_to_dict_list(diagnostics), compile_wall_time_s


def _fields_only_host_state(jax_state, previous_state: SimulationState, context: StaticContext) -> SimulationState:
    """Materialize only fields/time for diagnostics while keeping kinetic state on the JAX side."""

    expected_n_phi = int(context.run.mesh.n_points_phi)
    phi = _field_from_jax_layout(jax_state.phi, context)
    apar = _field_from_jax_layout(jax_state.apar, context)
    bpar = _field_from_jax_layout(jax_state.bpar, context)
    if phi.ndim != 2 or int(phi.shape[0]) != expected_n_phi:
        raise ValueError(
            f"field arrays must be full toroidal with leading n_phi={expected_n_phi}; got phi shape {phi.shape}."
        )
    return SimulationState(
        time=float(np.asarray(jax_state.time)),
        step_index=int(np.asarray(jax_state.step_index)),
        fields=FieldState(phi=phi, apar=apar, bpar=bpar),
        species=previous_state.species,
        metadata={
            "schema": "genejax.workflows.run.fields_only_state.v1",
            "state_kind": "jax_execution_fields_only",
            "state_topology": "toroidal",
            "n_phi": expected_n_phi,
            "distribution_location": "jax_run_cache",
        },
    )


def _field_from_jax_layout(value, context: StaticContext) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim != 3:
        raise ValueError(f"field arrays must be compressed or structured tiles; got shape {arr.shape}.")
    field_mesh = context.metadata.get("field_mesh", {})
    cart_i = np.asarray(field_mesh.get("cart_i"), dtype=np.int32)
    cart_j = np.asarray(field_mesh.get("cart_j"), dtype=np.int32)
    if cart_i.size == 0 or cart_j.size == 0:
        raise ValueError("structured field tile conversion requires field_mesh cart_i/cart_j metadata")
    local_i = cart_i - int(np.min(cart_i))
    local_j = cart_j - int(np.min(cart_j))
    return arr[:, local_i, local_j]


def _override_gmg_sweeps(
    static,
    *,
    gmg_presweeps: int | None,
    gmg_postsweeps: int | None,
    gmg_coarsest_sweeps: int | None,
) -> None:
    if gmg_presweeps is not None:
        static.field_solver_arrays["gmg_presweeps"] = int(gmg_presweeps)
    if gmg_postsweeps is not None:
        static.field_solver_arrays["gmg_postsweeps"] = int(gmg_postsweeps)
    if gmg_coarsest_sweeps is not None:
        static.field_solver_arrays["gmg_coarsest_sweeps"] = int(gmg_coarsest_sweeps)


def _jax_mesh_layout(field_solver: str, ohms_law_backend: str) -> str:
    return "structured" if "jax_gmg_structured" in {str(field_solver), str(ohms_law_backend)} else "compressed"


def _structured_layout_report(context: StaticContext) -> dict[str, object] | None:
    field_mesh = context.metadata.get("field_mesh", {})
    cart_i = np.asarray(field_mesh.get("cart_i"), dtype=np.int32)
    cart_j = np.asarray(field_mesh.get("cart_j"), dtype=np.int32)
    if cart_i.size == 0 or cart_j.size == 0:
        return None
    shape_i = int(np.max(cart_i) - np.min(cart_i) + 1)
    shape_j = int(np.max(cart_j) - np.min(cart_j) + 1)
    return {
        "field_shape": (int(context.run.mesh.n_points_phi), shape_i, shape_j),
        "distribution_mesh_shape": (shape_i, shape_j),
    }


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
                field_values.append(int(field["iterations"]))
            if isinstance(ohm, dict) and "iterations" in ohm:
                ohm_values.append(int(ohm["iterations"]))
    final = diagnostics.get("final_field_solve", {})
    if isinstance(final, dict) and "iterations" in final:
        field_values.append(int(final["iterations"]))
    return {
        "field_max": max(field_values, default=0),
        "ohm_max": max(ohm_values, default=0),
    }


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
    if args.params is not None and args.namelist is not None:
        raise SystemExit("pass either a positional namelist or --params, not both")
    path = args.params if args.params is not None else args.namelist
    if path is None:
        path = Path("params_in.txt")
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"namelist not found: {path}")
    return path


def _resolve_mesh_path(args: argparse.Namespace, params_path: Path) -> Path:
    if args.mesh is None:
        path = params_path.parent / "mesh.nc"
    else:
        path = Path(args.mesh)
    if args.mesh is not None and not path.is_absolute():
        path = params_path.parent / path
    if not path.exists():
        raise SystemExit(f"mesh file not found: {path}. Run genejax.mesh first or pass --mesh.")
    return path


def _resolve_equilibrium_path(args: argparse.Namespace, params_path: Path) -> Path:
    if args.equilibrium is not None:
        path = Path(args.equilibrium)
    else:
        run = read_run_config(params_path)
        path = Path(run.numerical_equilibrium.path_to_netcdf)
        if not path.is_absolute():
            path = params_path.parent / path
        if path.is_dir() and run.numerical_equilibrium.equilibrium_case:
            path = path / f"{run.numerical_equilibrium.equilibrium_case}.nc"
        if path.suffix == "" and run.numerical_equilibrium.equilibrium_case and not path.exists():
            path = path.with_suffix(".nc")
    if args.equilibrium is not None and not path.is_absolute():
        path = params_path.parent / path
    if not path.exists():
        raise SystemExit(
            "equilibrium file not found: "
            f"{path}. Pass --equilibrium or set equi_numerical_params.path_to_netcdf."
        )
    return path


def _resolve_output_dir(args: argparse.Namespace, params_path: Path) -> Path:
    if args.output_dir is None:
        return params_path.parent / "genejax_run"
    path = Path(args.output_dir)
    if not path.is_absolute():
        path = params_path.parent / path
    return path


def _resolve_summary_path(args: argparse.Namespace, output_dir: Path) -> Path:
    if args.summary is None:
        return output_dir / "genejax_run_summary.json"
    return Path(args.summary)


def _prepare_output_dir(output_dir: Path, *, params_path: Path, overwrite: bool) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise SystemExit(f"output dir is not empty: {output_dir}. Pass --overwrite or choose another --output-dir.")
        if output_dir.resolve() == params_path.parent.resolve():
            raise SystemExit("refusing to --overwrite the case directory itself; choose a dedicated --output-dir.")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
