"""Memory profile GeneJAX production stepping without section timing overhead."""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from genejax.io.params import read_run_config
from genejax.workflows.profile_cli import _iteration_report, _override_gmg_sweeps
from genejax.workflows.run_cli import (
    _configure_jax_backend_from_gpu_offload,
    _initial_context_and_state,
    _jax_mesh_layout,
    _resolve_equilibrium_path,
    _resolve_mesh_path,
    _resolve_params_path,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("namelist", nargs="?", type=Path)
    parser.add_argument("--params", type=Path, default=None)
    parser.add_argument("--mesh", type=Path, default=None)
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
        "--mode",
        choices=(
            "production",
            "stage-fused-production",
            "stage-fused-lowmem-production",
            "sections",
            "sectioned-production",
        ),
        default="stage-fused-lowmem-production",
        help=(
            "Memory profiling policy. stage-fused-lowmem-production is the production default; "
            "production, stage-fused-production, sectioned-production, and sections are archived "
            "diagnostic modes."
        ),
    )
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    parser.add_argument("--iterative-atol", type=float, default=1.0e-12)
    parser.add_argument("--iterative-maxiter", type=int, default=15)
    parser.add_argument("--gmg-preconditioner-precision", choices=("fp64", "fp32"), default="fp32")
    parser.add_argument("--gmg-presweeps", type=int, default=None)
    parser.add_argument("--gmg-postsweeps", type=int, default=None)
    parser.add_argument("--gmg-coarsest-sweeps", type=int, default=None)
    parser.add_argument("--sample-interval", type=float, default=0.05)
    parser.add_argument("--allocator", choices=("default", "platform", "cuda_malloc_async"), default="cuda_malloc_async")
    parser.add_argument("--preallocate", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("genejax_memory_profile.json"))
    parser.add_argument("--keep-samples", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--_child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_events-file", type=Path, default=None, help=argparse.SUPPRESS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args._child:
        if args._events_file is None:
            raise SystemExit("internal error: --_events-file is required in child mode")
        return _child_main(args, args._events_file)
    return _parent_main(args)


def _parent_main(args: argparse.Namespace) -> int:
    if args.sample_interval <= 0.0:
        raise SystemExit("--sample-interval must be positive")
    output_path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    events_file = output_path.with_suffix(output_path.suffix + ".events.jsonl")

    command = [
        sys.executable,
        "-m",
        "genejax.workflows.memory_profile_cli",
        *(arg for arg in sys.argv[1:] if arg != "--_child"),
        "--_child",
        "--_events-file",
        str(events_file),
    ]
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    run = read_run_config(_resolve_params_path(args))
    if bool(run.gpu_offload.use_gpu_offload):
        env.setdefault("JAX_PLATFORMS", "cuda")
        if not bool(args.preallocate):
            env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        if args.allocator == "platform":
            env.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
        elif args.allocator == "cuda_malloc_async":
            env.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")

    print("[memory] starting monitored child", flush=True)
    print(f"[memory] command: {' '.join(command)}", flush=True)
    print(f"[memory] output: {output_path}", flush=True)
    print(f"[memory] sample_interval: {args.sample_interval}", flush=True)
    print(f"[memory] JAX_PLATFORMS: {env.get('JAX_PLATFORMS', '<default>')}", flush=True)
    print(f"[memory] XLA_PYTHON_CLIENT_PREALLOCATE: {env.get('XLA_PYTHON_CLIENT_PREALLOCATE', '<default>')}", flush=True)
    print(f"[memory] XLA_PYTHON_CLIENT_ALLOCATOR: {env.get('XLA_PYTHON_CLIENT_ALLOCATOR', '<default>')}", flush=True)
    print(f"[memory] TF_GPU_ALLOCATOR: {env.get('TF_GPU_ALLOCATOR', '<default>')}", flush=True)
    gpu_inventory = _gpu_inventory()
    if gpu_inventory:
        for index, item in enumerate(gpu_inventory):
            print(
                f"[memory] gpu[{index}]: name={item.get('name', '<unknown>')} "
                f"total={_format_mib(item.get('memory_total_mib'))} "
                f"free={_format_mib(item.get('memory_free_mib'))} "
                f"used={_format_mib(item.get('memory_used_mib'))}",
                flush=True,
            )

    if events_file.exists():
        events_file.unlink()
    start = time.time()
    proc = subprocess.Popen(command, env=env)
    samples: list[dict[str, Any]] = []
    rusage_peak_rss = None
    while True:
        waited_pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
        now = time.time()
        samples.append(
            {
                "time": now,
                "elapsed_s": now - start,
                "host_rss_mib": _rss_mib(proc.pid),
                "gpu_process_mib": _gpu_process_mib(proc.pid),
                "gpu_total_mib": _gpu_total_mib(),
            }
        )
        if waited_pid == proc.pid:
            proc.returncode = os.waitstatus_to_exitcode(status)
            rusage_peak_rss = _rusage_maxrss_mib(rusage.ru_maxrss)
            break
        time.sleep(float(args.sample_interval))

    events = _read_events(events_file)
    report = _build_parent_report(
        args,
        command=command,
        returncode=int(proc.returncode),
        samples=samples,
        events=events,
        rusage_peak_rss=rusage_peak_rss,
    )
    if not bool(args.keep_samples):
        report.pop("samples", None)
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _print_parent_summary(report)
    print(f"[memory] wrote {output_path}", flush=True)
    return int(proc.returncode)


def _child_main(args: argparse.Namespace, events_file: Path) -> int:
    events_file.parent.mkdir(parents=True, exist_ok=True)
    events_file.write_text("", encoding="utf-8")

    params_path = _resolve_params_path(args)
    mesh_path = _resolve_mesh_path(args, params_path)
    equilibrium_path = _resolve_equilibrium_path(args, params_path)
    run = read_run_config(params_path)
    total_steps = int(args.steps if args.steps is not None else run.time_loop.n_timesteps)
    warmup_steps = int(args.warmup_steps)
    measured_steps = total_steps - warmup_steps
    if total_steps <= 0:
        raise SystemExit("--steps must be positive")
    if args.mode in {"production", "stage-fused-production", "stage-fused-lowmem-production", "sectioned-production"} and measured_steps <= 0:
        raise SystemExit("--steps must exceed --warmup-steps")

    _event(events_file, "meta", params=str(params_path), mesh=str(mesh_path), equilibrium=str(equilibrium_path))
    device_backend = _configure_jax_backend_from_gpu_offload(run)
    from genejax.jax.integrator import compile_production_runner, make_solver_state
    from genejax.workflows.jax_runtime import build_jax_static_context, to_jax_state

    ohms_law_backend = str(args.ohms_law_backend or args.field_solver)
    _event(
        events_file,
        "configured",
        device_backend=device_backend,
        field_solver=str(args.field_solver),
        ohms_law_backend=ohms_law_backend,
        mode=str(args.mode),
        total_steps=total_steps,
        warmup_steps=warmup_steps,
    )

    with _phase(events_file, "setup"):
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
        _block(state)

    if args.mode == "sections":
        _run_section_diagnosis(events_file, state, static, solver)
        _event(events_file, "done", shape=tuple(int(x) for x in state.f.shape))
        return 0

    if args.mode == "sectioned-production":
        from genejax.jax.integrator import run_steps_sectioned

        for index in range(warmup_steps):
            with _phase(events_file, f"warmup_step_{index + 1}", step=index + 1):
                state, diagnostics = run_steps_sectioned(state, static, solver_state=solver, n_steps=1)
                _block((state, diagnostics))
            _event(events_file, "step_diagnostics", step=index + 1, warmup=True, **_iteration_report(diagnostics))

        for index in range(measured_steps):
            step = warmup_steps + index + 1
            with _phase(events_file, f"measured_step_{step}", step=step):
                state, diagnostics = run_steps_sectioned(state, static, solver_state=solver, n_steps=1)
                _block((state, diagnostics))
            _event(events_file, "step_diagnostics", step=step, warmup=False, **_iteration_report(diagnostics))

        _event(events_file, "done", shape=tuple(int(x) for x in state.f.shape))
        return 0

    if args.mode in {"stage-fused-production", "stage-fused-lowmem-production"}:
        from genejax.jax.integrator import make_stage_fused_runner

        runner = make_stage_fused_runner(
            static,
            solver_state=solver,
            split_accumulate=args.mode == "stage-fused-lowmem-production",
        )
        with _phase(events_file, "compile"):
            runner.precompile(state)

        for index in range(warmup_steps):
            with _phase(events_file, f"warmup_step_{index + 1}", step=index + 1):
                state, diagnostics = runner(state, n_steps=1)
                _block((state, diagnostics))
            _event(events_file, "step_diagnostics", step=index + 1, warmup=True, **_iteration_report(diagnostics))

        for index in range(measured_steps):
            step = warmup_steps + index + 1
            with _phase(events_file, f"measured_step_{step}", step=step):
                state, diagnostics = runner(state, n_steps=1)
                _block((state, diagnostics))
            _event(events_file, "step_diagnostics", step=step, warmup=False, **_iteration_report(diagnostics))

        _event(events_file, "done", shape=tuple(int(x) for x in state.f.shape))
        return 0

    with _phase(events_file, "compile"):
        compiled = compile_production_runner(state, static, solver_state=solver, n_steps=1, donate_state=True)

    for index in range(warmup_steps):
        with _phase(events_file, f"warmup_step_{index + 1}", step=index + 1):
            state, diagnostics = compiled(state)
            _block((state, diagnostics))
        _event(events_file, "step_diagnostics", step=index + 1, warmup=True, **_iteration_report(diagnostics))

    for index in range(measured_steps):
        step = warmup_steps + index + 1
        with _phase(events_file, f"measured_step_{step}", step=step):
            state, diagnostics = compiled(state)
            _block((state, diagnostics))
        _event(events_file, "step_diagnostics", step=step, warmup=False, **_iteration_report(diagnostics))

    _event(events_file, "done", shape=tuple(int(x) for x in state.f.shape))
    return 0


def _run_section_diagnosis(events_file: Path, state, static, solver) -> None:
    """Run one RK stage as isolated JIT sections for memory attribution."""

    import jax

    from genejax.jax.integrator import _solve_fields, _solve_ohms, replace_jax_fields
    from genejax.jax.operators import collision_moments, coulomb_logarithm, field_inputs
    from genejax.jax.stage import (
        compute_ohm_buffers,
        compute_pre_dynamic_rhs,
        finish_rhs_with_epar,
    )

    with _phase(events_file, "section_collog"):
        collog_fn = jax.jit(
            lambda state_arg: coulomb_logarithm(collision_moments(state_arg.f, static), static)
        )
        collog = collog_fn(state)
        _block(collog)

    with _phase(events_file, "section_field_inputs"):
        field_inputs_fn = jax.jit(lambda state_arg: field_inputs(state_arg.f, static))
        inputs = field_inputs_fn(state)
        _block(inputs)

    with _phase(events_file, "section_field_solve"):
        field_solve_fn = jax.jit(
            lambda state_arg, inputs_arg: _solve_fields(
                state_arg,
                static,
                inputs_arg,
                solver,
                initial_guess=(state_arg.phi, state_arg.apar, state_arg.bpar),
            )
        )
        phi, apar, bpar, field_info = field_solve_fn(state, inputs)
        _block((phi, apar, bpar, field_info))
        stage_state = replace_jax_fields(state, phi=phi, apar=apar, bpar=bpar)

    with _phase(events_file, "section_pre_dynamic_rhs"):
        pre_dynamic_fn = jax.jit(
            lambda state_arg, collog_arg: compute_pre_dynamic_rhs(
                state_arg,
                static,
                collog_arg,
                collect_metrics=False,
            )[0]
        )
        pre_dynamic_df = pre_dynamic_fn(stage_state, collog)
        _block(pre_dynamic_df)

    with _phase(events_file, "section_ohm_buffers"):
        ohm_buffers_fn = jax.jit(
            lambda state_arg, pre_dynamic_arg: compute_ohm_buffers(
                state_arg,
                pre_dynamic_arg,
                static,
            )
        )
        lambda_ohm, b_ohm, dfdvp = ohm_buffers_fn(stage_state, pre_dynamic_df)
        _block((lambda_ohm, b_ohm, dfdvp))

    with _phase(events_file, "section_ohm_solve"):
        ohm_solve_fn = jax.jit(
            lambda state_arg, lambda_arg, b_arg: _solve_ohms(
                state_arg,
                static,
                lambda_arg,
                b_arg,
                solver,
                initial_guess=None,
            )
        )
        e_parallel, ohm_info = ohm_solve_fn(stage_state, lambda_ohm, b_ohm)
        _block((e_parallel, ohm_info))

    with _phase(events_file, "section_finish_rhs"):
        finish_rhs_fn = jax.jit(
            lambda state_arg, pre_dynamic_arg, e_parallel_arg: finish_rhs_with_epar(
                state_arg,
                pre_dynamic_arg,
                e_parallel_arg,
                static,
                dfdvp=dfdvp,
                collect_metrics=False,
            )[0]
        )
        rhs = finish_rhs_fn(stage_state, pre_dynamic_df, e_parallel)
        _block(rhs)

    _event(
        events_file,
        "section_diagnostics",
        field_iterations=int(np.asarray(field_info.iterations).max()),
        ohm_iterations=int(np.asarray(ohm_info.iterations).max()),
        rhs_max_abs=float(np.asarray(jax.numpy.max(jax.numpy.abs(rhs)))),
    )


class _phase:
    def __init__(self, path: Path, name: str, **data: Any):
        self.path = path
        self.name = name
        self.data = data
        self.t0 = 0.0

    def __enter__(self):
        self.t0 = perf_counter()
        _event(self.path, "phase_begin", phase=self.name, **self.data)
        return self

    def __exit__(self, exc_type, exc, tb):
        _event(
            self.path,
            "phase_end",
            phase=self.name,
            elapsed_s=perf_counter() - self.t0,
            failed=exc_type is not None,
            **self.data,
        )
        return False


def _event(path: Path, event: str, **data: Any) -> None:
    payload = {
        "event": event,
        "time": time.time(),
        "child_maxrss_mib": _rusage_maxrss_mib(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        **data,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_json_value(payload), sort_keys=True) + "\n")
        fh.flush()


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
    if hasattr(value, "_asdict"):
        for item in value:
            _block(item)


def _read_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            events.append({"event": "decode_error", "raw": line, "time": None})
    return events


def _build_parent_report(
    args: argparse.Namespace,
    *,
    command: list[str],
    returncode: int,
    samples: list[dict[str, Any]],
    events: list[dict[str, Any]],
    rusage_peak_rss: float | None,
) -> dict[str, Any]:
    peaks = _sample_peaks(samples)
    if rusage_peak_rss is not None:
        peaks["host_rss_mib"] = max(peaks.get("host_rss_mib") or 0.0, rusage_peak_rss)
    phases = _phase_reports(samples, events)
    return {
        "schema": "genejax.memory_profile.v1",
        "returncode": int(returncode),
        "command": command,
        "sample_interval_s": float(args.sample_interval),
        "gpu_inventory": _gpu_inventory(),
        "peaks": peaks,
        "phases": phases,
        "events": events,
        "samples": samples,
    }


def _sample_peaks(samples: list[dict[str, Any]]) -> dict[str, float | None]:
    return {
        key: _max_optional(sample.get(key) for sample in samples)
        for key in ("host_rss_mib", "gpu_process_mib", "gpu_total_mib")
    }


def _phase_reports(samples: list[dict[str, Any]], events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    begins: dict[str, dict[str, Any]] = {}
    reports: list[dict[str, Any]] = []
    for event in events:
        if event.get("event") == "phase_begin":
            begins[str(event.get("phase"))] = event
        elif event.get("event") == "phase_end":
            name = str(event.get("phase"))
            begin = begins.get(name)
            if begin is None:
                continue
            start = float(begin["time"])
            end = float(event["time"])
            phase_samples = [sample for sample in samples if start <= float(sample["time"]) <= end]
            reports.append(
                {
                    "phase": name,
                    "start_time": start,
                    "end_time": end,
                    "elapsed_s": float(event.get("elapsed_s", end - start)),
                    "failed": bool(event.get("failed", False)),
                    "peaks": _sample_peaks(phase_samples),
                    "child_maxrss_mib": event.get("child_maxrss_mib"),
                    "samples": len(phase_samples),
                }
            )
    return reports


def _max_optional(values) -> float | None:
    seen = [float(value) for value in values if value is not None]
    return max(seen) if seen else None


def _rss_mib(pid: int) -> float | None:
    try:
        result = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], check=False, capture_output=True, text=True)
    except OSError:
        return None
    if result.returncode != 0:
        return None
    text = result.stdout.strip()
    if not text:
        return None
    try:
        return float(text.splitlines()[-1].strip()) / 1024.0
    except ValueError:
        return None


def _gpu_process_mib(pid: int) -> float | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    total = 0.0
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            sample_pid = int(parts[0])
            used_mib = float(parts[1])
        except ValueError:
            continue
        if sample_pid == pid:
            total += used_mib
    return total if total > 0.0 else None


def _gpu_total_mib() -> float | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    values = []
    for line in result.stdout.splitlines():
        try:
            values.append(float(line.strip()))
        except ValueError:
            pass
    return max(values) if values else None


def _gpu_inventory() -> list[dict[str, Any]]:
    if shutil.which("nvidia-smi") is None:
        return []
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return []
    if result.returncode != 0:
        return []
    items = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            continue
        name, total, free, used = parts
        try:
            items.append(
                {
                    "name": name,
                    "memory_total_mib": float(total),
                    "memory_free_mib": float(free),
                    "memory_used_mib": float(used),
                }
            )
        except ValueError:
            continue
    return items


def _rusage_maxrss_mib(maxrss: int) -> float | None:
    if maxrss <= 0:
        return None
    if sys.platform == "darwin":
        return float(maxrss) / (1024.0 * 1024.0)
    return float(maxrss) / 1024.0


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, list):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return value


def _format_mib(value: float | None) -> str:
    return "unavailable" if value is None else f"{value:.1f} MiB"


def _print_parent_summary(report: dict[str, Any]) -> None:
    print("\nGeneJAX Memory Profile Summary")
    print(f"exit code: {report['returncode']}")
    peaks = report["peaks"]
    print(f"peak host RSS: {_format_mib(peaks.get('host_rss_mib'))}")
    print(f"peak GPU process: {_format_mib(peaks.get('gpu_process_mib'))}")
    print(f"peak GPU total: {_format_mib(peaks.get('gpu_total_mib'))}")
    for phase in report["phases"]:
        phase_peaks = phase["peaks"]
        print(
            f"{phase['phase']}: elapsed={phase['elapsed_s']:.3f}s "
            f"gpu_proc_peak={_format_mib(phase_peaks.get('gpu_process_mib'))} "
            f"host_peak={_format_mib(phase_peaks.get('host_rss_mib'))} "
            f"child_maxrss={_format_mib(phase.get('child_maxrss_mib'))}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
