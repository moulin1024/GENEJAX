"""Run GeneJAX time stepping and write GENEX-style outputs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import asdict, replace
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
        "--sharded-restart-dir",
        type=Path,
        default=None,
        help=(
            "Sharded restart directory produced by genejax.init. Required only when "
            "params_time_loop.start_from_checkpoint=.true.; analytic starts initialize in memory."
        ),
    )
    parser.add_argument(
        "--phi-partitions",
        type=int,
        default=None,
        help=(
            "Optional consistency check for params_parallelization.n_procs_phi. "
            "Sharded runs read the partition count from the namelist."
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
        choices=("jax_direct", "jax_gmg"),
        default="jax_gmg",
    )
    parser.add_argument(
        "--ohms-law-backend",
        choices=("jax_direct", "jax_gmg"),
        default=None,
    )
    parser.add_argument(
        "--jit-mode",
        choices=("fused", "stage-fused", "stage-fused-lowmem", "sectioned"),
        default="sectioned",
        help=(
            "JIT execution policy. sectioned is the production default; "
            "fused, stage-fused, and stage-fused-lowmem are fallback modes."
        ),
    )
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    parser.add_argument("--iterative-atol", type=float, default=1.0e-12)
    parser.add_argument("--iterative-maxiter", type=int, default=15)
    parser.add_argument("--gmg-preconditioner-precision", choices=("fp64", "fp32"), default="fp32")
    parser.add_argument(
        "--field-solve-distribution",
        choices=("owner_broadcast", "equation_split"),
        default="owner_broadcast",
        help="How sharded field solves use non-phi lanes.",
    )
    parser.add_argument(
        "--step-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Collect sharded step diagnostics. Disabled by default for the fast-JIT sharded path.",
    )
    parser.add_argument(
        "--section-blocking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "In sharded --jit-mode sectioned, block after every section and print per-section timings. "
            "Disabled by default because it substantially slows steady-state timesteps."
        ),
    )
    parser.add_argument(
        "--section-static-ohm-b-mode",
        choices=("analytic", "split", "components"),
        default="split",
        help=(
            "Static Ohm-b implementation for sharded --jit-mode sectioned. "
            "split is the conservative production default; components and analytic are experimental fused modes."
        ),
    )
    parser.add_argument(
        "--section-mu-chunk-size",
        type=int,
        default=None,
        help=(
            "Local mu planes per split static Ohm-b section in sharded --jit-mode sectioned. "
            "Defaults to local mu size. Must divide local mu size; larger values reduce launch overhead at higher peak memory."
        ),
    )
    parser.add_argument(
        "--skip-initial-field-solve",
        action="store_true",
        help="Trust fields from the sharded restart and skip the initial sharded field solve compile/execute.",
    )
    parser.add_argument(
        "--precompile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Precompile sharded runtime kernels before entering the time loop.",
    )
    parser.add_argument(
        "--precompile-only",
        action="store_true",
        help="Build sharded state, run optional initial field solve, precompile kernels, write summary, and exit.",
    )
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
    sharding_config_for_main = _resolve_runtime_sharding_from_params(args, params_path)
    if _should_use_sharded_runtime(args, sharding_config_for_main):
        device_backend = _configure_jax_platform_env_from_gpu_offload(run)
        return _run_phi_sharded(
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
            ohms_law_backend=str(args.ohms_law_backend or args.field_solver),
        )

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

    if n_timesteps > 0:
        precompile_report = _precompile_run_stage_fused(
            state,
            context,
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
        )
    else:
        precompile_report = {"enabled": False, "reason": "n_timesteps=0"}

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
            "precompile_wall": float(precompile_report.get("elapsed_s", 0.0)),
            "advance_wall_per_step_mean": float(
                (total_advance_wall_time_s - total_compile_wall_time_s) / n_timesteps
            )
            if n_timesteps > 0
            else 0.0,
            "step_io_wall_per_step_mean": float(total_step_io_wall_time_s / n_timesteps)
            if n_timesteps > 0
            else 0.0,
        },
        "precompile": precompile_report,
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
        f"precompile_total={float(precompile_report.get('elapsed_s', 0.0)):.3f}s "
        f"advance_total={net_advance_total_s:.3f}s{compile_summary} io_total={total_step_io_wall_time_s:.3f}s",
        flush=True,
    )
    return 0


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


def _configure_jax_platform_env_from_gpu_offload(run) -> str:
    if not bool(run.gpu_offload.use_gpu_offload):
        return "cpu-or-default"
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
    return "cuda"


def _run_phi_sharded(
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
    if args.input_restart is not None:
        raise SystemExit("--input-restart is not supported for sharded runtime; use --sharded-restart-dir with start_from_checkpoint=.true.")
    if str(args.jit_mode) not in {"stage-fused", "stage-fused-lowmem", "sectioned"}:
        raise SystemExit("sharded run currently supports --jit-mode stage-fused, stage-fused-lowmem, or sectioned")
    if bool(args.precompile_only) and not bool(args.precompile):
        raise SystemExit("--precompile-only requires --precompile")

    distributed_initialized = False
    distributed_config = None
    shutdown_jax_distributed = None
    if bool(args.jax_distributed):
        from genejax.jax.distributed import (
            initialize_jax_distributed_from_environment,
            shutdown_jax_distributed,
        )

        distributed_config = initialize_jax_distributed_from_environment(coordinator_port=args.coordinator_port)
        distributed_initialized = True

    try:
        import jax

        from genejax.jax.distributed import (
            addressable_phi_shards,
            make_runtime_mesh,
            process_summary,
            validate_runtime_sharding_ready,
        )
        from genejax.jax.integrator import (
            make_sectioned_sharded_runner,
            make_solver_state,
            make_stage_fused_sharded_runner,
            prepare_cached_coulomb_logarithm,
            solve_fields_for_state_sharded_spmd,
        )
        from genejax.jax.sharding import make_runtime_layout
        from genejax.workflows.jax_runtime import (
            build_jax_static_context,
            make_phi_sharded_initial_jax_state,
            make_sharded_initial_jax_state_from_context,
            solve_diagnostics_to_dict,
            step_diagnostics_to_dict,
        )

        process_index = int(jax.process_index())
        process_count = int(jax.process_count())
        is_primary = process_index == 0

        _run_primary_print(is_primary, "[run] starting GeneJAX phi-sharded time loop")
        _run_primary_print(is_primary, f"[run] params: {params_path}")
        _run_primary_print(is_primary, f"[run] mesh: {mesh_path}")
        _run_primary_print(is_primary, f"[run] equilibrium: {equilibrium_path}")
        _run_primary_print(is_primary, f"[run] sharded restart dir: {args.sharded_restart_dir}")
        _run_primary_print(is_primary, f"[run] output dir: {output_dir}")
        _run_primary_print(is_primary, f"[run] dt: {dt}")
        _run_primary_print(is_primary, f"[run] n_timesteps: {n_timesteps}")
        _run_primary_print(is_primary, f"[run] device backend: {device_backend}")
        _run_primary_print(is_primary, f"[run] JAX backend: {jax.default_backend()}")
        _run_primary_print(is_primary, f"[run] process: {process_summary()}")
        if distributed_config is not None:
            _run_primary_print(is_primary, f"[run] distributed: {asdict(distributed_config)}")
        _run_primary_print(is_primary, f"[run] field solver: {args.field_solver}")
        _run_primary_print(is_primary, f"[run] Ohm solver: {ohms_law_backend}")
        _run_primary_print(is_primary, f"[run] JIT mode: {args.jit_mode}")

        _preflight_output_dir(output_dir, params_path=params_path, overwrite=bool(args.overwrite))
        if is_primary:
            _prepare_output_dir(output_dir, params_path=params_path, overwrite=bool(args.overwrite))
        _sync_global_run("genejax_run_phi_sharded_output_ready")
        setup_t0 = perf_counter()
        context = build_static_context_from_ref(
            params_path=params_path,
            mesh_path=mesh_path,
            equilibrium_path=equilibrium_path,
            spline_backend=args.spline_backend,
            rk4_substeps=args.rk4_substeps,
        )
        context = _apply_initial_perturbation_override(args, context)
        if dt != float(context.run.time_loop.dt):
            context = replace(context, run=replace(context.run, time_loop=replace(context.run.time_loop, dt=dt)))
        if n_timesteps != int(context.run.time_loop.n_timesteps):
            context = replace(
                context,
                run=replace(context.run, time_loop=replace(context.run.time_loop, n_timesteps=n_timesteps)),
            )
        static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
        _override_gmg_sweeps(
            static,
            gmg_presweeps=args.gmg_presweeps,
            gmg_postsweeps=args.gmg_postsweeps,
            gmg_coarsest_sweeps=args.gmg_coarsest_sweeps,
        )
        sharding_config = _resolve_runtime_sharding_from_params(args, params_path)
        runtime_mesh = make_runtime_mesh(sharding_config)
        runtime_layout = make_runtime_layout(sharding_config, runtime_mesh)
        start_from_checkpoint = bool(context.run.time_loop.start_from_checkpoint)
        if start_from_checkpoint:
            if args.sharded_restart_dir is None:
                raise SystemExit(
                    "params_time_loop.start_from_checkpoint=.true. requires --sharded-restart-dir for sharded runs"
                )
            initial_state_source = "sharded_restart"
            state = make_phi_sharded_initial_jax_state(args.sharded_restart_dir, context, runtime_mesh)
        else:
            initial_state_source = "in_memory_initial_condition"
            state = make_sharded_initial_jax_state_from_context(context, runtime_mesh, sharding_config)
        validate_runtime_sharding_ready(state, sharding_config)
        shards = addressable_phi_shards(state.f)
        cached_collog = prepare_cached_coulomb_logarithm(state, static, layout=runtime_layout)
        if cached_collog is not None:
            _block_jax(cached_collog)
        solver_state = make_solver_state(
            field_solver=str(args.field_solver),
            ohms_law_backend=ohms_law_backend,
            iterative_tol=float(args.iterative_tol),
            iterative_atol=float(args.iterative_atol),
            iterative_maxiter=int(args.iterative_maxiter),
            gmg_preconditioner_precision=str(args.gmg_preconditioner_precision),
            field_solve_distribution=str(args.field_solve_distribution),
            cached_collog=cached_collog,
        )
        section_mu_chunk_size = _resolve_section_mu_chunk_size(args.section_mu_chunk_size, state, runtime_layout)
        if str(args.jit_mode) == "sectioned":
            runner = make_sectioned_sharded_runner(
                static,
                runtime_layout,
                solver_state=solver_state,
                block_between_sections=bool(args.section_blocking),
                collect_diagnostics=bool(args.step_diagnostics),
                section_progress=_run_section_progress if is_primary and bool(args.section_blocking) else None,
                static_ohm_b_mode=str(args.section_static_ohm_b_mode),
                section_mu_chunk_size=section_mu_chunk_size,
            )
        else:
            runner = make_stage_fused_sharded_runner(
                static,
                runtime_layout,
                solver_state=solver_state,
                block_between_stages=str(args.jit_mode) == "stage-fused-lowmem",
                split_accumulate=str(args.jit_mode) == "stage-fused-lowmem",
                collect_diagnostics=bool(args.step_diagnostics),
            )
        setup_s = perf_counter() - setup_t0
        setup_timing = _aggregate_run_timing(setup_s)
        _run_primary_print(is_primary, f"[run] sharding: {sharding_config.to_parallelization_dict()}")
        _run_primary_print(is_primary, f"[run] start_from_checkpoint: {start_from_checkpoint}")
        _run_primary_print(is_primary, f"[run] initial state source: {initial_state_source}")
        _run_primary_print(is_primary, f"[run] addressable phi shards per rank: {len(shards)}")
        _run_primary_print(
            is_primary,
            "[run] shapes: "
            f"f={tuple(int(x) for x in state.f.shape)} "
            f"phi={tuple(int(x) for x in state.phi.shape)} "
            f"local_f={tuple(int(x) for x in state.f.addressable_shards[0].data.shape)} "
            f"local_phi={tuple(int(x) for x in state.phi.addressable_shards[0].data.shape)}",
        )
        _run_primary_print(is_primary, f"[run] GMG config: {_run_gmg_config_report(static)}")
        _run_primary_print(is_primary, f"[run] step diagnostics: {bool(args.step_diagnostics)}")
        if str(args.jit_mode) == "sectioned":
            _run_primary_print(is_primary, f"[run] section blocking: {bool(args.section_blocking)}")
            _run_primary_print(is_primary, f"[run] section static Ohm-b mode: {args.section_static_ohm_b_mode}")
            _run_primary_print(is_primary, f"[run] section mu chunk size: {section_mu_chunk_size}")

        if bool(args.skip_initial_field_solve):
            _run_primary_print(
                is_primary,
                f"[run] skipping initial field solve; trusting fields from {initial_state_source}",
            )
            initial_solve_compile_s = 0.0
            initial_solve_compile_timing = _aggregate_run_timing(0.0)
            initial_solve_s = 0.0
            initial_solve_timing = _aggregate_run_timing(0.0)
            initial_solve_diag = None
        else:
            _sync_global_run("genejax_run_phi_initial_field_solve_compile_start")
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
            _sync_global_run("genejax_run_phi_initial_field_solve_compile_done")
            initial_solve_compile_s = perf_counter() - initial_solve_compile_t0
            initial_solve_compile_timing = _aggregate_run_timing(initial_solve_compile_s)
            if is_primary:
                print(
                    f"[run] initial field solve compile: max={initial_solve_compile_timing['max_s']:.6f}s "
                    f"mean={initial_solve_compile_timing['mean_s']:.6f}s",
                    flush=True,
                )

            _sync_global_run("genejax_run_phi_initial_field_solve_execute_start")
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

        if bool(args.precompile):
            _sync_global_run("genejax_run_phi_precompile_start")
            compile_t0 = perf_counter()
            runner.precompile(state, progress=_run_precompile_progress if is_primary else None)
            _sync_global_run("genejax_run_phi_precompile_done")
            compile_s = perf_counter() - compile_t0
            compile_timing = _aggregate_run_timing(compile_s)
            if is_primary:
                print(
                    f"[run] precompile: max={compile_timing['max_s']:.6f}s "
                    f"mean={compile_timing['mean_s']:.6f}s",
                    flush=True,
                )
        else:
            _run_primary_print(is_primary, "[run] skipping explicit precompile; first step will compile lazily")
            compile_s = 0.0
            compile_timing = _aggregate_run_timing(0.0)
        precompile_report = list(getattr(runner, "precompile_report", []))
        n_loop_timesteps = 0 if bool(args.precompile_only) else int(n_timesteps)
        if bool(args.precompile_only):
            _run_primary_print(is_primary, "[run] precompile-only requested; skipping time loop")

        step_reports = []
        step_timing_reports = []
        time_loop_t0 = perf_counter()
        for step in range(1, int(n_loop_timesteps) + 1):
            if is_primary:
                print(f"[run] sharded step {step}/{n_timesteps}: barrier start", flush=True)
            _sync_global_run(f"genejax_run_phi_step_{step}_start")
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
            step_reports.append(
                {
                    "step": int(step),
                    "time": float(np.asarray(state.time)),
                    "elapsed_s": float(step_s),
                    "timing": step_timing,
                    "diagnostics": diag_dict,
                    "solver_iterations": _solver_iteration_summary(diag_dict),
                }
            )
            if is_primary:
                print(
                    f"[run] sharded step {step}/{n_timesteps}: "
                    f"max={step_timing['max_s']:.6f}s mean={step_timing['mean_s']:.6f}s "
                    f"rank0={step_timing['rank0_s']:.6f}s "
                    f"t={float(np.asarray(state.time)):.12g}",
                    flush=True,
                )
        time_loop_wall_time_s = perf_counter() - time_loop_t0
        time_loop_timing = _aggregate_run_timing(time_loop_wall_time_s)

        final_shards = []
        all_finite = _jax_state_finite(state)
        for shard in shards:
            final_shards.append(
                {
                    **asdict(shard),
                    "f_shape": [
                        int(shard.local_size),
                        int(state.f.shape[1]),
                        int(state.f.shape[2]),
                        int(state.f.shape[3]),
                        int(state.f.shape[4]),
                    ],
                    "phi_shape": [int(shard.local_size), int(state.phi.shape[1])],
                }
            )
        all_finite = _aggregate_run_all_finite(all_finite)
        step_times = [float(item["max_s"]) for item in step_timing_reports]
        summary = {
            "schema": "genejax.workflows.run.phi_sharded.v1",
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
            "phi_partitions": int(sharding_config.phi),
            "sharding": sharding_config.to_parallelization_dict(),
            "jit_mode": str(args.jit_mode),
            "step_diagnostics": bool(args.step_diagnostics),
            "section_blocking": bool(args.section_blocking),
            "section_static_ohm_b_mode": str(args.section_static_ohm_b_mode),
            "section_mu_chunk_size": int(section_mu_chunk_size),
            "skip_initial_field_solve": bool(args.skip_initial_field_solve),
            "precompile_enabled": bool(args.precompile),
            "precompile_only": bool(args.precompile_only),
            "field_solver": str(args.field_solver),
            "ohms_law_backend": ohms_law_backend,
            "dt": float(dt),
            "n_timesteps": int(n_timesteps),
            "shapes": {
                "f": [int(x) for x in state.f.shape],
                "phi": [int(x) for x in state.phi.shape],
                "local_f": [int(x) for x in state.f.addressable_shards[0].data.shape],
                "local_phi": [int(x) for x in state.phi.addressable_shards[0].data.shape],
            },
            "gmg_config": _run_gmg_config_report(static),
            "final_step": int(np.asarray(state.step_index)),
            "final_time": float(np.asarray(state.time)),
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
            },
            "time_loop_timing": time_loop_timing,
            "step_timing_reports": step_timing_reports,
            "steps": step_reports,
            "shards": final_shards,
            "all_finite": bool(all_finite),
        }
        if is_primary:
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            summary_path.write_text(json.dumps(_json_safe(summary), indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"[run] wrote sharded summary {summary_path}", flush=True)
            print(
                f"[run] sharded done final_step={summary['final_step']} final_time={summary['final_time']:.12g} "
                f"mean_step_global_max={summary['timings_s']['advance_wall_per_step_mean']:.6f}s",
                flush=True,
            )
        return 0 if all_finite else 1
    finally:
        if distributed_initialized and shutdown_jax_distributed is not None:
            shutdown_jax_distributed(barrier_name="genejax_run_phi_sharded_done")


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


def _resolve_section_mu_chunk_size(value: int | None, state, layout) -> int:
    kinetic = getattr(layout, "kinetic", None)
    if kinetic is not None:
        mu_partitions = int(kinetic.mu)
    else:
        mesh = getattr(layout, "mesh", layout)
        mu_partitions = int(getattr(mesh, "shape", {}).get("mu", 1))
    if int(state.f.shape[-1]) % mu_partitions != 0:
        raise ValueError(
            "section_mu_chunk_size resolution requires global mu size divisible by mu partitions; "
            f"got mu_size={int(state.f.shape[-1])}, mu_partitions={mu_partitions}"
        )
    local_mu_size = int(state.f.shape[-1]) // mu_partitions
    chunk_size = local_mu_size if value is None else int(value)
    if chunk_size <= 0:
        raise ValueError(f"section_mu_chunk_size must be positive; got {chunk_size}")
    if chunk_size > local_mu_size:
        raise ValueError(
            "section_mu_chunk_size cannot exceed local mu size; "
            f"got section_mu_chunk_size={chunk_size}, local_mu_size={local_mu_size}"
        )
    if local_mu_size % chunk_size != 0:
        raise ValueError(
            "section_mu_chunk_size must divide local mu size to keep a single compiled chunk shape; "
            f"got section_mu_chunk_size={chunk_size}, local_mu_size={local_mu_size}"
        )
    return chunk_size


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


def _resolve_runtime_sharding_from_params(args: argparse.Namespace, params_path: Path):
    from genejax.jax.sharding import RuntimeShardingConfig
    from genejax.workflows.build_restart.sharded import read_parallelization_config

    parallel = read_parallelization_config(params_path)
    config = RuntimeShardingConfig.from_parallelization(parallel)
    try:
        config.require_supported_runtime()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if int(config.phi) <= 0:
        raise SystemExit(f"params_parallelization.n_procs_phi must be positive; got {config.phi}")
    if args.phi_partitions is not None and int(args.phi_partitions) != int(config.phi):
        raise SystemExit(
            "--phi-partitions is only a consistency check for sharded runs; "
            f"got CLI value {int(args.phi_partitions)} but params_parallelization.n_procs_phi={config.phi}"
        )
    return config


def _should_use_sharded_runtime(args: argparse.Namespace, config) -> bool:
    return args.sharded_restart_dir is not None or int(config.size) > 1


def _resolve_phi_partitions_from_params(args: argparse.Namespace, params_path: Path) -> int:
    """Compatibility helper for callers that still need only the phi count."""

    return int(_resolve_runtime_sharding_from_params(args, params_path).phi)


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


def _apply_initial_perturbation_override(args: argparse.Namespace, context: StaticContext) -> StaticContext:
    if args.initial_perturbation == "params":
        return context
    initial_condition = replace(
        context.run.initial_condition,
        initial_perturbation=str(args.initial_perturbation),
        noise_level=0.0 if str(args.initial_perturbation) == "none" else context.run.initial_condition.noise_level,
    )
    return replace(context, run=replace(context.run, initial_condition=initial_condition))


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


def _precompile_run_stage_fused(
    state: SimulationState,
    context: StaticContext,
    *,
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
) -> dict[str, object]:
    if str(jit_mode) not in {"stage-fused", "stage-fused-lowmem"}:
        return {"enabled": False, "reason": f"jit_mode={jit_mode!r} does not use stage-fused precompile"}

    from genejax.jax.integrator import make_solver_state, make_stage_fused_runner
    from genejax.jax.operators import collision_moments, coulomb_logarithm
    from genejax.workflows.jax_runtime import build_jax_static_context, to_jax_state

    cache = context.metadata.setdefault("_genejax_run_cache", {})
    t0 = perf_counter()
    static = cache.get("jax_static_context")
    if static is None:
        print("[run] preparing JAX static context", flush=True)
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
        print("[run] transferring initial state to JAX device", flush=True)
        jax_state = to_jax_state(
            state,
            context,
            field_layout=_jax_mesh_layout(field_solver, ohms_law_backend),
        )
        cache["jax_state"] = jax_state

    cached_collog = cache.get("cached_collog")
    if cached_collog is None and int(static.config.coll_type_id) == 1:
        print("[run] preparing cached Coulomb logarithm", flush=True)
        cached_collog = coulomb_logarithm(collision_moments(jax_state.f, static), static)
        _block_jax(cached_collog)
        cache["cached_collog"] = cached_collog

    runner_key = _stage_fused_runner_key(
        field_solver=field_solver,
        ohms_law_backend=ohms_law_backend,
        iterative_tol=iterative_tol,
        iterative_atol=iterative_atol,
        iterative_maxiter=iterative_maxiter,
        gmg_preconditioner_precision=gmg_preconditioner_precision,
        gmg_presweeps=gmg_presweeps,
        gmg_postsweeps=gmg_postsweeps,
        gmg_coarsest_sweeps=gmg_coarsest_sweeps,
        jit_mode=jit_mode,
    )
    runner_cache = cache.setdefault("stage_fused_runners", {})
    if runner_key in runner_cache:
        elapsed_s = perf_counter() - t0
        return {"enabled": True, "already_cached": True, "elapsed_s": float(elapsed_s)}

    solver_state = make_solver_state(
        field_solver=field_solver,
        ohms_law_backend=ohms_law_backend,
        iterative_tol=float(iterative_tol),
        iterative_atol=float(iterative_atol),
        iterative_maxiter=int(iterative_maxiter),
        gmg_preconditioner_precision=str(gmg_preconditioner_precision),
        cached_collog=cached_collog,
    )
    runner = make_stage_fused_runner(
        static,
        solver_state=solver_state,
        split_accumulate=str(jit_mode) == "stage-fused-lowmem",
    )
    print("[run] precompiling stage-fused production kernels", flush=True)
    runner.precompile(jax_state, progress=_run_precompile_progress)
    runner_cache[runner_key] = runner
    elapsed_s = perf_counter() - t0
    print(f"[run] precompile complete: {elapsed_s:.3f}s", flush=True)
    return {
        "enabled": True,
        "already_cached": False,
        "jit_mode": str(jit_mode),
        "elapsed_s": float(elapsed_s),
    }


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
    from genejax.jax.integrator import (
        compile_production_runner,
        make_solver_state,
        make_stage_fused_runner,
        run_steps_sectioned,
    )
    from genejax.jax.operators import collision_moments, coulomb_logarithm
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
        runner_key = _stage_fused_runner_key(
            field_solver=field_solver,
            ohms_law_backend=ohms_law_backend,
            iterative_tol=iterative_tol,
            iterative_atol=iterative_atol,
            iterative_maxiter=iterative_maxiter,
            gmg_preconditioner_precision=gmg_preconditioner_precision,
            gmg_presweeps=gmg_presweeps,
            gmg_postsweeps=gmg_postsweeps,
            gmg_coarsest_sweeps=gmg_coarsest_sweeps,
            jit_mode=jit_mode,
        )
        runner_cache = cache.setdefault("stage_fused_runners", {})
        runner = runner_cache.get(runner_key)
        compile_wall_time_s = 0.0
        if runner is None:
            print("[run] precompiling stage-fused production kernels", flush=True)
            compile_t0 = perf_counter()
            runner = make_stage_fused_runner(
                static,
                solver_state=solver_state,
                split_accumulate=str(jit_mode) == "stage-fused-lowmem",
            )
            runner.precompile(jax_state, progress=_run_precompile_progress)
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


def _stage_fused_runner_key(
    *,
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
) -> tuple[object, ...]:
    return (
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


def _run_precompile_progress(event: str, name: str, index: int, total: int) -> None:
    if total:
        print(f"[run] precompile {event}: {name} {index}/{total}", flush=True)
        return
    print(f"[run] precompile {event}: {name}", flush=True)


def _run_section_progress(event: str, name: str, stage: int, elapsed_s: float | None = None) -> None:
    location = "final" if int(stage) == 0 else f"stage {int(stage)}"
    if event == "done" and elapsed_s is not None:
        print(f"[run] section {location}: {name} done elapsed={float(elapsed_s):.6f}s", flush=True)
        return
    print(f"[run] section {location}: {name} {event}", flush=True)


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
    return "compressed"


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


def _preflight_output_dir(output_dir: Path, *, params_path: Path, overwrite: bool) -> None:
    if not output_dir.exists() or not any(output_dir.iterdir()):
        return
    if not overwrite:
        raise SystemExit(f"output dir is not empty: {output_dir}. Pass --overwrite or choose another --output-dir.")
    if output_dir.resolve() == params_path.parent.resolve():
        raise SystemExit("refusing to --overwrite the case directory itself; choose a dedicated --output-dir.")


def _prepare_output_dir(output_dir: Path, *, params_path: Path, overwrite: bool) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise SystemExit(f"output dir is not empty: {output_dir}. Pass --overwrite or choose another --output-dir.")
        if output_dir.resolve() == params_path.parent.resolve():
            raise SystemExit("refusing to --overwrite the case directory itself; choose a dedicated --output-dir.")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
