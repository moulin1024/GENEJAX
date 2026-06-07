"""Profile GeneJAX time stepping from a case namelist."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from genejax.io.params import read_run_config
from genejax.workflows.context import build_static_context_from_ref
from genejax.workflows.run_cli import (
    _configure_jax_backend_from_gpu_offload,
    _configure_jax_platform_env_from_gpu_offload,
    _initial_context_and_state,
    _jax_mesh_layout,
    _resolve_equilibrium_path,
    _resolve_mesh_path,
    _resolve_params_path,
    _resolve_runtime_sharding_from_params,
    _structured_layout_report,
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
    parser.add_argument("--input-restart", type=Path, default=None)
    parser.add_argument(
        "--sharded-restart-dir",
        type=Path,
        default=None,
        help="Profile from a runtime-sharded initial restart directory produced by genejax.init.",
    )
    parser.add_argument(
        "--phi-partitions",
        type=int,
        default=None,
        help=(
            "Optional consistency check for params_parallelization.n_procs_phi. "
            "Sharded profiles read the full runtime sharding config from the namelist."
        ),
    )
    parser.add_argument(
        "--jax-distributed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Initialize JAX distributed for sharded profiles from Slurm/GeneJAX environment variables.",
    )
    parser.add_argument("--coordinator-port", type=int, default=None)
    parser.add_argument("--initial-perturbation", choices=("params", "none", "deterministic_noise"), default="params")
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
        default="stage-fused-lowmem",
        help=(
            "JIT execution policy. stage-fused-lowmem is the production default; "
            "fused, stage-fused, and sectioned are archived diagnostic modes."
        ),
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Total compiled production steps to execute. Defaults to params_time_loop.n_timesteps.",
    )
    parser.add_argument("--warmup-steps", type=int, default=1, help="Initial production steps excluded from timing.")
    parser.add_argument("--full-profile-warmup", type=int, default=1)
    parser.add_argument(
        "--full-profile-samples",
        type=int,
        default=1,
        help="Number of synchronous full-step profile samples to collect; the lowest profiled-work sample is reported.",
    )
    parser.add_argument(
        "--gmg-internal-profile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add diagnostic GMG V-cycle section timings inside the full-step profile.",
    )
    parser.add_argument("--gmg-profile-repeats", type=int, default=1)
    parser.add_argument("--gmg-profile-scope", choices=("first", "all"), default="first")
    parser.add_argument(
        "--bicgstab-internal-profile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Add diagnostic BiCGSTAB section timings inside the full-step profile.",
    )
    parser.add_argument("--bicgstab-profile-scope", choices=("first", "all"), default="first")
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
    parser.add_argument("--gmg-presweeps", type=int, default=None)
    parser.add_argument("--gmg-postsweeps", type=int, default=None)
    parser.add_argument("--gmg-coarsest-sweeps", type=int, default=None)
    parser.add_argument(
        "--full-step-profile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Run the slow synchronous full RK4 section profile after production timing.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON profile output.")
    parser.add_argument(
        "--xprof-trace-dir",
        type=Path,
        default=None,
        help=(
            "Optional JAX/XProf trace output directory. When set, only measured production "
            "steps are traced; setup, compile, warmup, and full-step diagnostics are excluded."
        ),
    )
    parser.add_argument(
        "--xprof-create-perfetto-trace",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also emit a Perfetto trace file from JAX profiler data.",
    )
    parser.add_argument(
        "--xprof-create-perfetto-link",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Ask JAX to create a Perfetto link when stopping the trace. Requires network access.",
    )
    parser.add_argument(
        "--xprof-block-between-stages",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "When XProf tracing stage-fused modes, block after each RK stage so physics "
            "TraceAnnotation durations include device execution instead of only dispatch."
        ),
    )
    parser.add_argument(
        "--xla-dump",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Emit XLA HLO/thunk dump files for command-buffer semantic attribution. "
            "Defaults to enabled when --xprof-trace-dir is set for a single process; "
            "multi-process profiles require explicit --xla-dump."
        ),
    )
    parser.add_argument(
        "--xla-dump-dir",
        type=Path,
        default=None,
        help=(
            "XLA dump directory. Defaults to <xprof-trace-dir>/xla_dump when XProf tracing "
            "is enabled, otherwise <output>.xla_dump if --output is set."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    xla_dump_report = _configure_xla_dump(args)
    params_path = _resolve_params_path(args)
    mesh_path = _resolve_mesh_path(args, params_path)
    equilibrium_path = _resolve_equilibrium_path(args, params_path)
    run = read_run_config(params_path)
    total_steps = int(args.steps if args.steps is not None else run.time_loop.n_timesteps)
    warmup_steps = int(args.warmup_steps)
    measured_steps = total_steps - warmup_steps
    if total_steps <= 0:
        raise SystemExit("--steps must be positive")
    if warmup_steps < 0:
        raise SystemExit("--warmup-steps must be non-negative")
    if measured_steps <= 0:
        raise SystemExit(
            f"--steps={total_steps} leaves no measured steps after --warmup-steps={warmup_steps}"
    )
    if args.sharded_restart_dir is not None:
        device_backend = _configure_jax_platform_env_from_gpu_offload(run)
        return _profile_runtime_sharded(
            args,
            params_path=params_path,
            mesh_path=mesh_path,
            equilibrium_path=equilibrium_path,
            run=run,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
            measured_steps=measured_steps,
            device_backend=device_backend,
            xla_dump_report=xla_dump_report,
        )

    device_backend = _configure_jax_backend_from_gpu_offload(run)
    from genejax.jax.integrator import (
        compile_production_runner,
        make_solver_state,
        make_stage_fused_runner,
        prepare_cached_coulomb_logarithm,
        run_steps_sectioned,
    )
    from genejax.workflows.jax_runtime import build_jax_static_context, to_jax_state

    ohms_law_backend = str(args.ohms_law_backend or args.field_solver)

    print("[profile] starting GeneJAX profile", flush=True)
    print(f"[profile] params: {params_path}", flush=True)
    print(f"[profile] mesh: {mesh_path}", flush=True)
    print(f"[profile] equilibrium: {equilibrium_path}", flush=True)
    print(f"[profile] device backend: {device_backend}", flush=True)
    print(f"[profile] field solver: {args.field_solver}", flush=True)
    print(f"[profile] Ohm solver: {ohms_law_backend}", flush=True)
    print(f"[profile] JIT mode: {args.jit_mode}", flush=True)
    print(f"[profile] total production steps: {total_steps}", flush=True)
    print(f"[profile] warmup steps excluded: {warmup_steps}", flush=True)
    print(f"[profile] measured steps: {measured_steps}", flush=True)
    if xla_dump_report.get("enabled"):
        print(f"[profile] XLA dump: {xla_dump_report['dump_dir']}", flush=True)

    setup_t0 = perf_counter()
    context, host_state = _initial_context_and_state(
        args,
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
    )
    static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
    state = to_jax_state(
        host_state,
        context,
        field_layout=_jax_mesh_layout(str(args.field_solver), ohms_law_backend),
    )
    _override_gmg_sweeps(static, args)
    cached_collog = prepare_cached_coulomb_logarithm(state, static)
    if cached_collog is not None:
        _profile_tools()._block(cached_collog)
    solver = make_solver_state(
        field_solver=str(args.field_solver),
        ohms_law_backend=ohms_law_backend,
        iterative_tol=float(args.iterative_tol),
        iterative_atol=float(args.iterative_atol),
        iterative_maxiter=int(args.iterative_maxiter),
        gmg_preconditioner_precision=str(args.gmg_preconditioner_precision),
        field_solve_distribution=str(args.field_solve_distribution),
        cached_collog=cached_collog,
    )
    _profile_tools()._block(state)
    setup_s = perf_counter() - setup_t0

    compiled = None
    stage_fused_runner = None
    if args.jit_mode == "fused":
        compile_t0 = perf_counter()
        compiled = compile_production_runner(state, static, solver_state=solver, n_steps=1, donate_state=True)
        compile_s = perf_counter() - compile_t0
    elif args.jit_mode in {"stage-fused", "stage-fused-lowmem"}:
        stage_fused_runner = make_stage_fused_runner(
            static,
            solver_state=solver,
            block_between_stages=bool(args.xprof_trace_dir is not None and args.xprof_block_between_stages),
            split_accumulate=args.jit_mode == "stage-fused-lowmem",
        )
        compile_t0 = perf_counter()
        stage_fused_runner.precompile(state)
        compile_s = perf_counter() - compile_t0
    else:
        compile_s = 0.0

    def advance_one_step(current_state):
        if args.jit_mode == "sectioned":
            return run_steps_sectioned(current_state, static, solver_state=solver, n_steps=1)
        if args.jit_mode in {"stage-fused", "stage-fused-lowmem"}:
            if stage_fused_runner is None:
                raise RuntimeError("stage-fused runner is missing")
            return stage_fused_runner(current_state, n_steps=1)
        if compiled is None:
            raise RuntimeError("compiled production runner is missing")
        return compiled(current_state)

    warmup_times = []
    for index in range(warmup_steps):
        t0 = perf_counter()
        state, diagnostics = advance_one_step(state)
        _profile_tools()._block((state, diagnostics))
        warmup_times.append(perf_counter() - t0)
        print(f"[profile] warmup step {index + 1}/{total_steps}: {warmup_times[-1]:.6f}s", flush=True)

    xprof_report = _start_xprof_trace(args)
    step_times = []
    step_iteration_reports = []
    try:
        for index in range(measured_steps):
            production_step = warmup_steps + index + 1
            t0 = perf_counter()
            with _xprof_step_annotation(index=index, production_step=production_step, total_steps=total_steps):
                state, diagnostics = advance_one_step(state)
                _profile_tools()._block((state, diagnostics))
            elapsed = perf_counter() - t0
            step_times.append(elapsed)
            step_iteration_reports.append(_iteration_report(diagnostics))
            print(
                f"[profile] measured step {production_step}/{total_steps}: {elapsed:.6f}s "
                f"field_iter={step_iteration_reports[-1]['field_max']} "
                f"ohm_iter={step_iteration_reports[-1]['ohm_max']}",
                flush=True,
            )
    finally:
        _stop_xprof_trace(xprof_report)

    full_profile = None
    if bool(args.full_step_profile):
        print("[profile] running synchronous full RK4 section profile...", flush=True)
        profiled_state, full_profile = _profile_tools()._profile_full_step(
            state,
            static,
            solver,
            warmup=int(args.full_profile_warmup),
            samples=int(args.full_profile_samples),
            gmg_internal_profile=bool(args.gmg_internal_profile),
            gmg_profile_repeats=int(args.gmg_profile_repeats),
            gmg_profile_scope=str(args.gmg_profile_scope),
            bicgstab_internal_profile=bool(args.bicgstab_internal_profile),
            bicgstab_profile_scope=str(args.bicgstab_profile_scope),
        )
        _profile_tools()._block(profiled_state)

    report = {
        "schema": "genejax.profile.case.v1",
        "params": str(params_path),
        "mesh": str(mesh_path),
        "equilibrium": str(equilibrium_path),
        "device_backend": device_backend,
        "field_solver": str(args.field_solver),
        "ohms_law_backend": ohms_law_backend,
        "jax_mesh_layout": _jax_mesh_layout(str(args.field_solver), ohms_law_backend),
        "structured_layout": _structured_layout_report(context),
        "jit_mode": str(args.jit_mode),
        "shape": tuple(int(x) for x in state.f.shape),
        "total_production_steps": total_steps,
        "warmup_steps": warmup_steps,
        "measured_steps": measured_steps,
        "setup_s": setup_s,
        "compile_s": compile_s,
        "warmup_times_s": warmup_times,
        "step_times_s": step_times,
        "step_iteration_reports": step_iteration_reports,
        "xprof": xprof_report,
        "xla_dump": xla_dump_report,
        "full_step_profile": full_profile,
    }
    _print_summary(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(_profile_tools()._json_value(report), indent=2) + "\n", encoding="utf-8")
        print(f"[profile] wrote {args.output}", flush=True)
    return 0


def _profile_runtime_sharded(
    args: argparse.Namespace,
    *,
    params_path: Path,
    mesh_path: Path,
    equilibrium_path: Path,
    run,
    total_steps: int,
    warmup_steps: int,
    measured_steps: int,
    device_backend: str,
    xla_dump_report: dict[str, object],
) -> int:
    if args.input_restart is not None:
        raise SystemExit("--input-restart cannot be combined with --sharded-restart-dir")
    if bool(args.full_step_profile):
        raise SystemExit("--full-step-profile is not implemented for --sharded-restart-dir")
    if str(args.jit_mode) not in {"stage-fused", "stage-fused-lowmem"}:
        raise SystemExit("sharded profile currently supports --jit-mode stage-fused or stage-fused-lowmem")

    ohms_law_backend = str(args.ohms_law_backend or args.field_solver)
    distributed_config = None
    distributed_initialized = False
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
            make_solver_state,
            make_stage_fused_sharded_runner,
            prepare_cached_coulomb_logarithm,
            solve_fields_for_state_sharded_spmd,
        )
        from genejax.jax.sharding import make_runtime_layout
        from genejax.workflows.jax_runtime import (
            build_jax_static_context,
            make_phi_sharded_initial_jax_state,
            solve_diagnostics_to_dict,
            step_diagnostics_to_dict,
        )

        process_index = int(jax.process_index())
        process_count = int(jax.process_count())
        is_primary = process_index == 0

        _profile_print(is_primary, "[profile] starting GeneJAX runtime-sharded profile")
        _profile_print(is_primary, f"[profile] params: {params_path}")
        _profile_print(is_primary, f"[profile] mesh: {mesh_path}")
        _profile_print(is_primary, f"[profile] equilibrium: {equilibrium_path}")
        _profile_print(is_primary, f"[profile] sharded restart dir: {args.sharded_restart_dir}")
        _profile_print(is_primary, f"[profile] device backend: {device_backend}")
        _profile_print(is_primary, f"[profile] JAX backend: {jax.default_backend()}")
        _profile_print(is_primary, f"[profile] process: {process_summary()}")
        if distributed_config is not None:
            _profile_print(is_primary, f"[profile] distributed: {asdict(distributed_config)}")
        _profile_print(is_primary, f"[profile] field solver: {args.field_solver}")
        _profile_print(is_primary, f"[profile] Ohm solver: {ohms_law_backend}")
        _profile_print(is_primary, f"[profile] JIT mode: {args.jit_mode}")
        _profile_print(is_primary, f"[profile] total production steps: {total_steps}")
        _profile_print(is_primary, f"[profile] warmup steps excluded: {warmup_steps}")
        _profile_print(is_primary, f"[profile] measured steps: {measured_steps}")
        if xla_dump_report.get("enabled"):
            _profile_print(is_primary, f"[profile] XLA dump: {xla_dump_report['dump_dir']}")
        elif xla_dump_report.get("reason"):
            _profile_print(is_primary, f"[profile] XLA dump disabled: {xla_dump_report['reason']}")

        setup_t0 = perf_counter()
        context = build_static_context_from_ref(
            params_path=params_path,
            mesh_path=mesh_path,
            equilibrium_path=equilibrium_path,
            spline_backend=args.spline_backend,
            rk4_substeps=args.rk4_substeps,
        )
        static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
        _override_gmg_sweeps(static, args)
        sharding_config = _resolve_runtime_sharding_from_params(args, params_path)
        runtime_mesh = make_runtime_mesh(sharding_config)
        runtime_layout = make_runtime_layout(sharding_config, runtime_mesh)
        state = make_phi_sharded_initial_jax_state(args.sharded_restart_dir, context, runtime_mesh)
        validate_runtime_sharding_ready(state, sharding_config)
        shards = addressable_phi_shards(state.f)
        cached_collog = prepare_cached_coulomb_logarithm(state, static, layout=runtime_layout)
        if cached_collog is not None:
            _profile_tools()._block(cached_collog)
        solver = make_solver_state(
            field_solver=str(args.field_solver),
            ohms_law_backend=ohms_law_backend,
            iterative_tol=float(args.iterative_tol),
            iterative_atol=float(args.iterative_atol),
            iterative_maxiter=int(args.iterative_maxiter),
            gmg_preconditioner_precision=str(args.gmg_preconditioner_precision),
            field_solve_distribution=str(args.field_solve_distribution),
            cached_collog=cached_collog,
        )
        runner = make_stage_fused_sharded_runner(
            static,
            runtime_layout,
            solver_state=solver,
            block_between_stages=str(args.jit_mode) == "stage-fused-lowmem"
            or bool(args.xprof_trace_dir is not None and args.xprof_block_between_stages),
            split_accumulate=str(args.jit_mode) == "stage-fused-lowmem",
            collect_diagnostics=True,
        )
        _profile_tools()._block(state)
        setup_s = perf_counter() - setup_t0
        _profile_print(is_primary, f"[profile] sharding: {sharding_config.to_parallelization_dict()}")
        _profile_print(is_primary, f"[profile] addressable phi shards per rank: {len(shards)}")

        _sync_global("genejax_profile_runtime_initial_field_solve_start")
        initial_solve_t0 = perf_counter()
        state, initial_solve_diag = solve_fields_for_state_sharded_spmd(state, static, solver, runtime_layout)
        _profile_tools()._block((state, initial_solve_diag))
        initial_solve_s = perf_counter() - initial_solve_t0
        _profile_print(is_primary, f"[profile] initial field solve: {initial_solve_s:.6f}s")

        _sync_global("genejax_profile_runtime_precompile_start")
        compile_t0 = perf_counter()
        runner.precompile(state)
        _sync_global("genejax_profile_runtime_precompile_done")
        compile_s = perf_counter() - compile_t0
        _profile_print(is_primary, f"[profile] compile: {compile_s:.6f}s")

        warmup_times = []
        warmup_timing_reports = []
        for index in range(warmup_steps):
            _sync_global(f"genejax_profile_runtime_warmup_{index}_start")
            t0 = perf_counter()
            state, diagnostics = runner(state, n_steps=1)
            _profile_tools()._block((state, diagnostics))
            elapsed = perf_counter() - t0
            warmup_times.append(elapsed)
            timing_report = _aggregate_step_timing(elapsed)
            warmup_timing_reports.append(timing_report)
            if is_primary:
                print(
                    f"[profile] warmup step {index + 1}/{total_steps}: "
                    f"max={timing_report['max_s']:.6f}s mean={timing_report['mean_s']:.6f}s",
                    flush=True,
                )

        xprof_report = _start_xprof_trace(args)
        local_step_times = []
        step_timing_reports = []
        step_iteration_reports = []
        step_diagnostics_reports = []
        try:
            for index in range(measured_steps):
                production_step = warmup_steps + index + 1
                _sync_global(f"genejax_profile_runtime_measured_{index}_start")
                t0 = perf_counter()
                with _xprof_step_annotation(index=index, production_step=production_step, total_steps=total_steps):
                    state, diagnostics = runner(state, n_steps=1)
                    _profile_tools()._block((state, diagnostics))
                elapsed = perf_counter() - t0
                local_step_times.append(elapsed)
                timing_report = _aggregate_step_timing(elapsed)
                step_timing_reports.append(timing_report)
                step_iteration_reports.append(_iteration_report(diagnostics))
                step_diagnostics_reports.append(step_diagnostics_to_dict(diagnostics))
                if is_primary:
                    print(
                        f"[profile] measured step {production_step}/{total_steps}: "
                        f"max={timing_report['max_s']:.6f}s mean={timing_report['mean_s']:.6f}s "
                        f"rank0={timing_report['rank0_s']:.6f}s "
                        f"field_iter={step_iteration_reports[-1]['field_max']} "
                        f"ohm_iter={step_iteration_reports[-1]['ohm_max']}",
                        flush=True,
                    )
        finally:
            _stop_xprof_trace(xprof_report)

        shard_reports = []
        all_finite = True
        for shard in shards:
            finite = _state_slice_finite(state, shard.start, shard.stop)
            all_finite = all_finite and finite
            shard_reports.append(
                {
                    **asdict(shard),
                    "f_shape": list(state.f[shard.start : shard.stop].shape),
                    "phi_shape": list(state.phi[shard.start : shard.stop].shape),
                    "finite": bool(finite),
                }
            )

        global_step_times = [float(item["max_s"]) for item in step_timing_reports]
        report = {
            "schema": "genejax.profile.case.runtime_sharded.v1",
            "params": str(params_path),
            "mesh": str(mesh_path),
            "equilibrium": str(equilibrium_path),
            "sharded_restart_dir": str(args.sharded_restart_dir),
            "device_backend": device_backend,
            "jax_backend": str(jax.default_backend()),
            "process_index": process_index,
            "process_count": process_count,
            "process": process_summary(),
            "distributed": None if distributed_config is None else asdict(distributed_config),
            "field_solver": str(args.field_solver),
            "ohms_law_backend": ohms_law_backend,
            "jit_mode": str(args.jit_mode),
            "shape": tuple(int(x) for x in state.f.shape),
            "runtime_config": sharding_config.to_parallelization_dict(),
            "runtime_layout": runtime_layout.report(),
            "phi_partitions": int(sharding_config.phi),
            "total_production_steps": total_steps,
            "warmup_steps": warmup_steps,
            "measured_steps": measured_steps,
            "setup_s": setup_s,
            "initial_field_solve_s": initial_solve_s,
            "compile_s": compile_s,
            "initial_field_solve": solve_diagnostics_to_dict(initial_solve_diag),
            "warmup_times_s": warmup_times,
            "warmup_timing_reports": warmup_timing_reports,
            "step_times_s": global_step_times,
            "local_step_times_s": local_step_times,
            "step_timing_reports": step_timing_reports,
            "step_iteration_reports": step_iteration_reports,
            "step_diagnostics": step_diagnostics_reports,
            "xprof": xprof_report,
            "xla_dump": xla_dump_report,
            "full_step_profile": None,
            "shards": shard_reports,
            "all_finite": bool(all_finite),
        }
        if is_primary:
            _print_summary(report)
        if is_primary and args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(_profile_tools()._json_value(report), indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"[profile] wrote {args.output}", flush=True)
        return 0 if all_finite else 1
    finally:
        if distributed_initialized and shutdown_jax_distributed is not None:
            shutdown_jax_distributed(barrier_name="genejax_profile_runtime_sharded_done")


def _override_gmg_sweeps(static, args: argparse.Namespace) -> None:
    if args.gmg_presweeps is not None:
        static.field_solver_arrays["gmg_presweeps"] = int(args.gmg_presweeps)
    if args.gmg_postsweeps is not None:
        static.field_solver_arrays["gmg_postsweeps"] = int(args.gmg_postsweeps)
    if args.gmg_coarsest_sweeps is not None:
        static.field_solver_arrays["gmg_coarsest_sweeps"] = int(args.gmg_coarsest_sweeps)


def _iteration_report(diagnostics) -> dict[str, int]:
    stages = diagnostics.stages
    return {
        "field_max": max(
            _max_int(stages.field_solve.iterations),
            _max_int(diagnostics.final_field_solve.iterations),
        ),
        "ohm_max": _max_int(stages.ohms_law.iterations),
        "final_field": _max_int(diagnostics.final_field_solve.iterations),
    }


def _max_int(value) -> int:
    arr = np.asarray(value)
    if arr.size == 0:
        return 0
    return int(arr.max())


def _state_slice_finite(state, start: int, stop: int) -> bool:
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


def _sync_global(name: str) -> None:
    try:
        import jax

        if int(jax.process_count()) <= 1:
            return
        from jax.experimental import multihost_utils

        multihost_utils.sync_global_devices(name)
    except Exception as exc:  # pragma: no cover - best-effort timing alignment
        print(f"[profile] sync {name!r} failed: {exc!r}", flush=True)


def _aggregate_step_timing(elapsed_s: float) -> dict[str, object]:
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
    except Exception as exc:  # pragma: no cover - best-effort profiling aggregation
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


def _profile_print(is_primary: bool, message: str) -> None:
    if is_primary:
        print(message, flush=True)


def _print_summary(report: dict[str, object]) -> None:
    step_times = report["step_times_s"]
    mean_step = sum(step_times) / len(step_times) if step_times else 0.0
    print("\nGeneJAX Profile Summary")
    print(f"shape: {tuple(report['shape'])}")
    print(
        f"steps: total={report['total_production_steps']} "
        f"warmup_excluded={report['warmup_steps']} measured={report['measured_steps']}"
    )
    print(f"jit mode: {report['jit_mode']}")
    print(f"setup: {report['setup_s']:.6f}s")
    print(f"compile: {report['compile_s']:.6f}s")
    label = "production step mean"
    if report.get("step_timing_reports") is not None:
        label = "production step mean (global max)"
    print(f"{label}: {mean_step:.6f}s")
    xprof = report.get("xprof")
    if isinstance(xprof, dict) and xprof.get("enabled"):
        print(f"xprof trace: {xprof['trace_dir']}")
    xla_dump = report.get("xla_dump")
    if isinstance(xla_dump, dict) and xla_dump.get("enabled"):
        print(f"xla dump: {xla_dump['dump_dir']}")
    if report.get("full_step_profile") is not None:
        _profile_tools()._print_full_step_profile(report["full_step_profile"])


def _configure_xla_dump(args: argparse.Namespace) -> dict[str, object]:
    process_count = _process_count_hint()
    if args.xla_dump is not None:
        enabled = bool(args.xla_dump)
        disabled_reason = "disabled by --no-xla-dump" if not enabled else None
    elif args.xprof_trace_dir is not None and process_count <= 1:
        enabled = True
        disabled_reason = None
    elif args.xprof_trace_dir is not None:
        enabled = False
        disabled_reason = "multi-process profile; pass --xla-dump to enable per-rank XLA dumps"
    else:
        enabled = False
        disabled_reason = "no --xprof-trace-dir and no explicit --xla-dump"
    if not enabled:
        return {
            "enabled": False,
            "reason": disabled_reason,
            "process_count_hint": int(process_count),
        }

    dump_dir = _resolve_xla_dump_dir(args)
    dump_dir.mkdir(parents=True, exist_ok=True)
    if "jax" in sys.modules:
        print(
            "[profile] warning: JAX was already imported before XLA dump flags were configured; "
            "XLA dump flags may not take effect.",
            flush=True,
        )

    existing = os.environ.get("XLA_FLAGS", "")
    requested_dump_flag = f"--xla_dump_to={dump_dir}"
    if "--xla_dump_to=" in existing:
        dump_to = _extract_xla_dump_to(existing)
        if dump_to and Path(dump_to) != dump_dir:
            raise SystemExit(
                "XLA_FLAGS already contains "
                f"--xla_dump_to={dump_to!r}, but --xla-dump-dir requested {str(dump_dir)!r}. "
                "Unset XLA_FLAGS or pass the same --xla-dump-dir."
            )
        flags_added: list[str] = []
    else:
        flags_added = [requested_dump_flag]

    for flag in ("--xla_dump_hlo_as_text", "--xla_dump_include_timestamp"):
        if flag not in existing and flag not in flags_added:
            flags_added.append(flag)
    if flags_added:
        os.environ["XLA_FLAGS"] = (existing + " " + " ".join(flags_added)).strip()

    return {
        "enabled": True,
        "dump_dir": str(dump_dir),
        "base_dump_dir": str(_resolve_base_xla_dump_dir(args)),
        "rank_scoped": bool(process_count > 1),
        "process_count_hint": int(process_count),
        "flags_added": flags_added,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
    }


def _resolve_xla_dump_dir(args: argparse.Namespace) -> Path:
    base = _resolve_base_xla_dump_dir(args)
    if _process_count_hint() > 1:
        return base / f"rank_{_process_index_hint():06d}"
    return base


def _resolve_base_xla_dump_dir(args: argparse.Namespace) -> Path:
    if args.xla_dump_dir is not None:
        return Path(args.xla_dump_dir)
    if args.xprof_trace_dir is not None:
        return Path(args.xprof_trace_dir) / "xla_dump"
    if args.output is not None:
        return Path(f"{args.output}.xla_dump")
    return Path("xla_dump")


def _extract_xla_dump_to(flags: str) -> str | None:
    for token in flags.split():
        if token.startswith("--xla_dump_to="):
            return token.split("=", 1)[1]
    return None


def _start_xprof_trace(args: argparse.Namespace) -> dict[str, object]:
    if args.xprof_trace_dir is None:
        return {"enabled": False}
    import jax

    base_trace_dir = Path(args.xprof_trace_dir)
    process_count = int(jax.process_count())
    process_index = int(jax.process_index())
    trace_dir = base_trace_dir / f"rank_{process_index:06d}" if process_count > 1 else base_trace_dir
    trace_dir.mkdir(parents=True, exist_ok=True)
    if process_index == 0:
        if process_count > 1:
            print(f"[profile] starting per-rank JAX/XProf trace: {base_trace_dir}", flush=True)
        else:
            print(f"[profile] starting JAX/XProf trace: {trace_dir}", flush=True)
    jax.profiler.start_trace(
        str(trace_dir),
        create_perfetto_link=bool(args.xprof_create_perfetto_link),
        create_perfetto_trace=bool(args.xprof_create_perfetto_trace),
    )
    return {
        "enabled": True,
        "base_trace_dir": str(base_trace_dir),
        "trace_dir": str(trace_dir),
        "trace_dirs": [
            str(base_trace_dir / f"rank_{rank:06d}") for rank in range(process_count)
        ]
        if process_count > 1
        else [str(trace_dir)],
        "rank_scoped": bool(process_count > 1),
        "process_index": process_index,
        "process_count": process_count,
        "scope": "measured_production_steps",
        "create_perfetto_trace": bool(args.xprof_create_perfetto_trace),
        "create_perfetto_link": bool(args.xprof_create_perfetto_link),
        "stopped": False,
    }


def _stop_xprof_trace(report: dict[str, object]) -> None:
    if not bool(report.get("enabled")) or bool(report.get("stopped")):
        return
    import jax

    if int(jax.process_index()) == 0:
        print("[profile] stopping JAX/XProf trace", flush=True)
    jax.profiler.stop_trace()
    report["stopped"] = True


def _process_count_hint() -> int:
    for key in ("GENEJAX_JAX_NUM_PROCESSES", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE"):
        raw = os.environ.get(key)
        if raw:
            try:
                return max(1, int(raw))
            except ValueError:
                pass
    return 1


def _process_index_hint() -> int:
    for key in ("GENEJAX_JAX_PROCESS_ID", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK"):
        raw = os.environ.get(key)
        if raw:
            try:
                return max(0, int(raw))
            except ValueError:
                pass
    return 0


def _xprof_step_annotation(*, index: int, production_step: int, total_steps: int):
    import jax

    return jax.profiler.TraceAnnotation(
        "genejax.profile.measured_step",
        index=int(index),
        production_step=int(production_step),
        total_steps=int(total_steps),
    )


def _profile_tools():
    module = sys.modules.get("_genejax_profile_tools")
    if module is not None:
        return module
    root = Path(__file__).resolve().parents[3]
    path = root / "tools" / "profile_jax_backend_runtime.py"
    if not path.exists():
        raise SystemExit(
            "genejax.profile currently requires tools/profile_jax_backend_runtime.py from the source checkout."
        )
    spec = importlib.util.spec_from_file_location("_genejax_profile_tools", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"failed to load profile helpers from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["_genejax_profile_tools"] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    raise SystemExit(main())
