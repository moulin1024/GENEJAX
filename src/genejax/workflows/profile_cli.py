"""Profile GeneJAX time stepping from a case namelist."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from genejax.io.params import read_run_config
from genejax.workflows.run_cli import (
    _configure_jax_backend_from_gpu_offload,
    _initial_context_and_state,
    _jax_mesh_layout,
    _resolve_equilibrium_path,
    _resolve_mesh_path,
    _resolve_params_path,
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
    parser.add_argument("--initial-perturbation", choices=("params", "none", "deterministic_noise"), default="params")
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
            "Defaults to enabled when --xprof-trace-dir is set."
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
    device_backend = _configure_jax_backend_from_gpu_offload(run)
    from genejax.jax.integrator import (
        compile_production_runner,
        make_stage_fused_runner,
        make_solver_state,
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
    solver = make_solver_state(
        field_solver=str(args.field_solver),
        ohms_law_backend=ohms_law_backend,
        iterative_tol=float(args.iterative_tol),
        iterative_atol=float(args.iterative_atol),
        iterative_maxiter=int(args.iterative_maxiter),
        gmg_preconditioner_precision=str(args.gmg_preconditioner_precision),
    )
    _override_gmg_sweeps(static, args)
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
    print(f"production step mean: {mean_step:.6f}s")
    xprof = report.get("xprof")
    if isinstance(xprof, dict) and xprof.get("enabled"):
        print(f"xprof trace: {xprof['trace_dir']}")
    xla_dump = report.get("xla_dump")
    if isinstance(xla_dump, dict) and xla_dump.get("enabled"):
        print(f"xla dump: {xla_dump['dump_dir']}")
    if report.get("full_step_profile") is not None:
        _profile_tools()._print_full_step_profile(report["full_step_profile"])


def _configure_xla_dump(args: argparse.Namespace) -> dict[str, object]:
    enabled = bool(args.xla_dump) if args.xla_dump is not None else args.xprof_trace_dir is not None
    if not enabled:
        return {"enabled": False}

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
        "flags_added": flags_added,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
    }


def _resolve_xla_dump_dir(args: argparse.Namespace) -> Path:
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

    trace_dir = Path(args.xprof_trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    print(f"[profile] starting JAX/XProf trace: {trace_dir}", flush=True)
    jax.profiler.start_trace(
        str(trace_dir),
        create_perfetto_link=bool(args.xprof_create_perfetto_link),
        create_perfetto_trace=bool(args.xprof_create_perfetto_trace),
    )
    return {
        "enabled": True,
        "trace_dir": str(trace_dir),
        "scope": "measured_production_steps",
        "create_perfetto_trace": bool(args.xprof_create_perfetto_trace),
        "create_perfetto_link": bool(args.xprof_create_perfetto_link),
        "stopped": False,
    }


def _stop_xprof_trace(report: dict[str, object]) -> None:
    if not bool(report.get("enabled")) or bool(report.get("stopped")):
        return
    import jax

    print("[profile] stopping JAX/XProf trace", flush=True)
    jax.profiler.stop_trace()
    report["stopped"] = True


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
