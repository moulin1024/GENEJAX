"""Command-line interface for initial restart generation."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from refactor.preprocessing.initial_restart.initial_state import generate_initial_restart
from refactor.preprocessing.initial_restart.sharded import generate_sharded_initial_restart
from refactor.runtime.context import build_static_context_from_ref


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--implementation",
        choices=("numpy", "cupy", "jax-distributed"),
        default=None,
        help=(
            "initial restart implementation: numpy full restart, cupy full restart, "
            "or distributed JAX sharded restart"
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("numpy", "cupy"),
        default=None,
        help="legacy alias used with --layout full/sharded; prefer --implementation",
    )
    parser.add_argument("--layout", choices=("full", "sharded"), default="full")
    parser.add_argument("--sharded-reduction", choices=("host", "jax"), default="host")
    parser.add_argument("--mesh", type=Path, required=True)
    parser.add_argument("--output-restart", type=Path, default=Path("refactor/audit_ref/generated/restart_initial.h5"))
    parser.add_argument("--output-dir", type=Path, default=Path("refactor/audit_ref/generated/restart_initial_sharded"))
    parser.add_argument("--equilibrium", type=Path, default=Path("refactor/audit_ref/default/TCV-X21.nc"))
    parser.add_argument("--params", type=Path, default=Path("refactor/audit_ref/default/params_in.txt"))
    parser.add_argument("--solve-initial-fields", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--initial-field-solver",
        choices=("scipy_direct", "jax_direct", "jax_gmg"),
        default="scipy_direct",
        help="solver used to initialize phi/apar/bpar in full restart files",
    )
    parser.add_argument("--n-levels", type=int, default=None, help="override params_mesh.n_levels for JAX initial field solves")
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    parser.add_argument("--iterative-atol", type=float, default=1.0e-12)
    parser.add_argument("--iterative-maxiter", type=int, default=15)
    parser.add_argument(
        "--serial-all-ranks",
        action="store_true",
        help="write all rank shards from one process for local smoke tests",
    )
    parser.add_argument("--jax-distributed", action="store_true")
    return parser.parse_args()


@dataclass(frozen=True)
class InitialRestartImplementation:
    name: str
    backend: str
    layout: str
    sharded_reduction: str
    jax_distributed: bool


def main() -> int:
    args = parse_args()
    implementation = _resolve_implementation(args)
    t0 = time.perf_counter()
    distributed_initialized = False
    print("[initial-restart] starting initial restart preprocessing", flush=True)
    print(f"[initial-restart] params: {args.params}", flush=True)
    print(f"[initial-restart] mesh: {args.mesh}", flush=True)
    print(f"[initial-restart] equilibrium: {args.equilibrium}", flush=True)
    print(f"[initial-restart] implementation: {implementation.name}", flush=True)
    print(f"[initial-restart] layout: {implementation.layout}", flush=True)
    if implementation.layout == "full":
        print(f"[initial-restart] output restart: {args.output_restart}", flush=True)
    else:
        print(f"[initial-restart] output dir: {args.output_dir}", flush=True)
    print(f"[initial-restart] backend: {implementation.backend}", flush=True)
    if implementation.layout == "full":
        print(f"[initial-restart] solve initial fields: {bool(args.solve_initial_fields)}", flush=True)
        if args.solve_initial_fields:
            print(f"[initial-restart] initial field solver: {args.initial_field_solver}", flush=True)
            if str(args.initial_field_solver).startswith("jax"):
                print(f"[initial-restart] JAX field n_levels: {args.n_levels}", flush=True)
    else:
        print("[initial-restart] initial fields: zero/recomputed by runtime", flush=True)
        print(f"[initial-restart] sharded reduction: {implementation.sharded_reduction}", flush=True)
        if implementation.jax_distributed:
            print("[initial-restart] jax distributed: auto", flush=True)

    jax_world = None
    if implementation.layout == "sharded" and implementation.sharded_reduction == "jax" and implementation.jax_distributed:
        distributed = _initialize_jax_distributed_from_environment()
        distributed_initialized = True
        from refactor.preprocessing.initial_restart.sharded import ProcessWorld

        jax_world = ProcessWorld(
            rank=distributed["process_id"],
            size=distributed["num_processes"],
        )
        print(
            "[initial-restart] jax distributed resolved: "
            f"process_id={distributed['process_id']} "
            f"num_processes={distributed['num_processes']} "
            f"coordinator={distributed['coordinator_address']} "
            f"local_device_ids={distributed['local_device_ids']}",
            flush=True,
        )

    context_t0 = time.perf_counter()
    context = build_static_context_from_ref(
        params_path=args.params,
        mesh_path=args.mesh,
        equilibrium_path=args.equilibrium,
        spline_backend="parallax-numpy",
    )
    context_elapsed = time.perf_counter() - context_t0
    context_memory = _memory_snapshot()
    print(f"[initial-restart] loaded runtime context in {context_elapsed:.3f}s", flush=True)

    if implementation.layout == "sharded":
        restart_t0 = time.perf_counter()
        report = generate_sharded_initial_restart(
            context,
            args.output_dir,
            params_path=args.params,
            mesh_path=args.mesh,
            equilibrium_path=args.equilibrium,
            backend=implementation.backend,
            reduction_backend=implementation.sharded_reduction,
            world=jax_world,
            serial_all_ranks=bool(args.serial_all_ranks),
        )
        restart_elapsed = time.perf_counter() - restart_t0
        total_elapsed = time.perf_counter() - t0
        print(f"[initial-restart] wrote sharded initial restart {args.output_dir}", flush=True)
        print(f"[initial-restart] sharded restart generation done in {restart_elapsed:.3f}s", flush=True)
        summary = {
            "implementation": implementation.name,
            "backend": implementation.backend,
            "layout": "sharded",
            "input_mesh": str(args.mesh),
            "sharded_restart": report,
            "memory": {"after_context_load": context_memory, "after_write": _memory_snapshot()},
            "timings_s": {
                "context_load": context_elapsed,
                "restart_generation": restart_elapsed,
                "total": total_elapsed,
            },
        }
        print("[initial-restart] product summary", flush=True)
        print(_format_sharded_product_summary(summary), flush=True)
        if distributed_initialized:
            _shutdown_jax_distributed()
        return 0

    restart_t0 = time.perf_counter()
    restart_path, report = generate_initial_restart(
        context,
        args.output_restart,
        solve_initial_fields=bool(args.solve_initial_fields),
        distribution_backend=implementation.backend,
        initial_field_solver=args.initial_field_solver,
        n_levels=args.n_levels,
        iterative_tol=args.iterative_tol,
        iterative_atol=args.iterative_atol,
        iterative_maxiter=args.iterative_maxiter,
    )
    restart_elapsed = time.perf_counter() - restart_t0
    total_elapsed = time.perf_counter() - t0
    print(f"[initial-restart] wrote initial restart {restart_path}", flush=True)
    print(f"[initial-restart] restart generation done in {restart_elapsed:.3f}s", flush=True)
    summary = {
        "implementation": implementation.name,
        "backend": implementation.backend,
        "layout": "full",
        "input_mesh": str(args.mesh),
        "restart": _restart_product_summary(restart_path, report),
        "memory": {
            "after_context_load": context_memory,
            **dict(report.get("memory", {})),
        },
        "timings_s": {
            "context_load": context_elapsed,
            "restart_generation": restart_elapsed,
            "total": total_elapsed,
        },
    }
    print("[initial-restart] product summary", flush=True)
    print(_format_product_summary(summary), flush=True)
    return 0


def _resolve_implementation(args: argparse.Namespace) -> InitialRestartImplementation:
    if args.implementation is not None:
        if args.implementation == "numpy":
            _reject_sharded_only_options(args, implementation=args.implementation)
            return InitialRestartImplementation(
                name="numpy",
                backend="numpy",
                layout="full",
                sharded_reduction="host",
                jax_distributed=False,
            )
        if args.implementation == "cupy":
            _reject_sharded_only_options(args, implementation=args.implementation)
            return InitialRestartImplementation(
                name="cupy",
                backend="cupy",
                layout="full",
                sharded_reduction="host",
                jax_distributed=False,
            )
        if args.backend is not None:
            raise ValueError("--implementation jax-distributed fixes the shard writer backend to numpy; do not pass --backend")
        if args.sharded_reduction != "host":
            raise ValueError("--implementation jax-distributed fixes --sharded-reduction internally; do not pass it")
        if args.jax_distributed:
            raise ValueError("--implementation jax-distributed enables distributed JAX internally; do not pass --jax-distributed")
        if args.serial_all_ranks:
            raise ValueError("--implementation jax-distributed writes addressable shards only; do not pass --serial-all-ranks")
        return InitialRestartImplementation(
            name="jax-distributed",
            backend="numpy",
            layout="sharded",
            sharded_reduction="jax",
            jax_distributed=True,
        )

    # Legacy compatibility path.
    backend = args.backend or "numpy"
    if args.layout == "full":
        return InitialRestartImplementation(
            name=backend,
            backend=backend,
            layout="full",
            sharded_reduction="host",
            jax_distributed=False,
        )
    name = "jax-distributed" if args.sharded_reduction == "jax" and args.jax_distributed else f"sharded-{args.sharded_reduction}"
    return InitialRestartImplementation(
        name=name,
        backend=backend,
        layout="sharded",
        sharded_reduction=args.sharded_reduction,
        jax_distributed=bool(args.jax_distributed),
    )


def _reject_sharded_only_options(args: argparse.Namespace, *, implementation: str) -> None:
    if args.layout != "full":
        raise ValueError(f"--implementation {implementation} uses the full layout; do not pass --layout {args.layout}")
    if args.sharded_reduction != "host":
        raise ValueError(f"--implementation {implementation} does not use --sharded-reduction")
    if args.jax_distributed:
        raise ValueError(f"--implementation {implementation} does not use --jax-distributed")
    if args.serial_all_ranks:
        raise ValueError(f"--implementation {implementation} does not use --serial-all-ranks")
    if args.backend is not None and args.backend != implementation:
        raise ValueError(f"--implementation {implementation} conflicts with --backend {args.backend}")


def _restart_product_summary(path: Path, report: dict[str, Any]) -> dict[str, Any]:
    restart_path = Path(path)
    return {
        "path": str(restart_path),
        "size_bytes": restart_path.stat().st_size if restart_path.exists() else None,
        "schema": report.get("schema"),
        "distribution_backend": report.get("distribution_backend"),
        "initial_fields": report.get("initial_fields"),
        "timings_s": report.get("timings"),
        "field_solve": _field_solve_summary(report.get("field_solve")),
        "memory": report.get("memory"),
    }


def _field_solve_summary(field_solve: Any) -> dict[str, Any] | None:
    if isinstance(field_solve, dict):
        return {
            "solver": field_solve.get("field_solver"),
            "effective_solver": field_solve.get("effective_field_solver"),
            "n_levels": field_solve.get("n_levels"),
            "hierarchy_points": field_solve.get("hierarchy_points", []),
            "max_residual_norm": field_solve.get("max_residual_norm"),
            "max_relative_residual": field_solve.get("max_relative_residual"),
        }
    if not isinstance(field_solve, list) or not field_solve:
        return None
    qn_times = []
    amp_times = []
    for entry in field_solve:
        if not isinstance(entry, dict):
            continue
        qn = entry.get("quasineutrality", {})
        amp = entry.get("ampere", {})
        if "elapsed_s" in qn:
            qn_times.append(float(qn["elapsed_s"]))
        if "elapsed_s" in amp:
            amp_times.append(float(amp["elapsed_s"]))
    return {
        "n_solves": len(field_solve),
        "quasineutrality_mean_s": float(np.mean(qn_times)) if qn_times else None,
        "ampere_mean_s": float(np.mean(amp_times)) if amp_times else None,
    }


def _format_product_summary(summary: dict[str, Any]) -> str:
    restart = summary["restart"]
    timings = summary["timings_s"]
    field_solve = restart.get("field_solve") or {}
    restart_timings = restart.get("timings_s") or {}
    memory = summary.get("memory") or {}
    phase_memory = [
        ("after context load", memory.get("after_context_load")),
        ("after distribution", memory.get("after_distribution")),
        ("after field solve", memory.get("after_field_solve")),
        ("after write", memory.get("after_write")),
    ]
    return "\n".join(
        [
            f"  Backend: {summary['backend']}",
            "  Timings:",
            f"    context load: {_format_seconds(timings.get('context_load'))}",
            f"    restart generation: {_format_seconds(timings.get('restart_generation'))}",
            f"    total: {_format_seconds(timings.get('total'))}",
            "  Inputs:",
            f"    mesh: {summary.get('input_mesh')}",
            "  Initial restart:",
            f"    path: {restart.get('path')}",
            f"    size: {_format_bytes(restart.get('size_bytes'))}",
            f"    distribution backend: {restart.get('distribution_backend')}",
            f"    initial fields: {restart.get('initial_fields')}",
            f"    field solve: {_format_field_solve_summary(field_solve)}",
            (
                "    internal timings: "
                f"distribution={_format_seconds(restart_timings.get('distribution_s'))} "
                f"field_solve={_format_seconds(restart_timings.get('field_solve_s'))} "
                f"write={_format_seconds(restart_timings.get('write_restart_s'))}"
            ),
            "  Memory:",
            *[
                f"    {name}: {_format_memory_snapshot(snapshot)}"
                for name, snapshot in phase_memory
            ],
        ]
    )


def _format_field_solve_summary(field_solve: dict[str, Any]) -> str:
    if not field_solve:
        return "none"
    if "solver" in field_solve:
        return (
            f"solver={field_solve.get('solver')} "
            f"effective={field_solve.get('effective_solver')} "
            f"levels={field_solve.get('n_levels')} "
            f"res={_format_scientific(field_solve.get('max_residual_norm'))} "
            f"rel={_format_scientific(field_solve.get('max_relative_residual'))}"
        )
    return (
        f"qn={_format_seconds(field_solve.get('quasineutrality_mean_s'))} "
        f"amp={_format_seconds(field_solve.get('ampere_mean_s'))} "
        f"n={field_solve.get('n_solves', 0)}"
    )


def _format_sharded_product_summary(summary: dict[str, Any]) -> str:
    restart = summary["sharded_restart"]
    timings = summary["timings_s"]
    memory = summary.get("memory") or {}
    written = restart.get("written_shards") or []
    total_bytes = sum(int(item.get("size_bytes") or 0) for item in written)
    parallel = restart.get("parallelization") or {}
    shard_lines = [
        (
            f"    rank {item.get('rank')}: "
            f"shape={tuple(item.get('shape') or ())} "
            f"size={_format_bytes(item.get('size_bytes'))} "
            f"path={item.get('path')}"
        )
        for item in written
    ]
    return "\n".join(
        [
            f"  Backend: {summary['backend']}",
            "  Timings:",
            f"    context load: {_format_seconds(timings.get('context_load'))}",
            f"    restart generation: {_format_seconds(timings.get('restart_generation'))}",
            f"    total: {_format_seconds(timings.get('total'))}",
            "  Inputs:",
            f"    mesh: {summary.get('input_mesh')}",
            "  Sharded initial restart:",
            f"    output dir: {restart.get('output_dir')}",
            f"    global shape: {tuple(restart.get('global_shape') or ())}",
            (
                "    parallelization: "
                f"phi={parallel.get('n_procs_phi')} "
                f"sp={parallel.get('n_procs_sp')} "
                f"vp={parallel.get('n_procs_vp')} "
                f"mu={parallel.get('n_procs_mu')} "
                f"size={parallel.get('size')}"
            ),
            f"    reduction backend: {restart.get('reduction_backend')}",
            f"    written shards: {len(written)}",
            f"    written size: {_format_bytes(total_bytes)}",
            *shard_lines,
            "  Memory:",
            f"    after context load: {_format_memory_snapshot(memory.get('after_context_load'))}",
            f"    after write: {_format_memory_snapshot(memory.get('after_write'))}",
        ]
    )


def _format_seconds(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}s"


def _format_bytes(value: Any) -> str:
    if value is None:
        return "n/a"
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024.0 or unit == "GiB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
    return f"{int(value)} B"


def _format_scientific(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3e}"


def _memory_snapshot() -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "rss_mib": _current_rss_mib(),
        "maxrss_mib": _maxrss_mib(),
    }
    cupy_memory = _cupy_memory_snapshot()
    if cupy_memory is not None:
        snapshot["cupy"] = cupy_memory
    return snapshot


def _current_rss_mib() -> float | None:
    try:
        with open("/proc/self/statm", encoding="utf-8") as file:
            fields = file.read().split()
    except OSError:
        return None
    if len(fields) < 2:
        return None
    try:
        resident_pages = int(fields[1])
    except ValueError:
        return None
    return resident_pages * float(os.sysconf("SC_PAGE_SIZE")) / (1024.0 * 1024.0)


def _maxrss_mib() -> float | None:
    maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if maxrss <= 0:
        return None
    if sys.platform == "darwin":
        return float(maxrss) / (1024.0 * 1024.0)
    return float(maxrss) / 1024.0


def _cupy_memory_snapshot() -> dict[str, float] | None:
    try:
        import cupy as cp
    except Exception:
        return None
    try:
        pool = cp.get_default_memory_pool()
        pinned = cp.get_default_pinned_memory_pool()
        return {
            "pool_used_mib": float(pool.used_bytes()) / (1024.0 * 1024.0),
            "pool_total_mib": float(pool.total_bytes()) / (1024.0 * 1024.0),
            "pinned_free_blocks": float(pinned.n_free_blocks()),
        }
    except Exception:
        return None


def _format_memory_snapshot(snapshot: Any) -> str:
    if not isinstance(snapshot, dict):
        return "n/a"
    parts = []
    if snapshot.get("rss_mib") is not None:
        parts.append(f"host_rss={_format_mib(snapshot.get('rss_mib'))}")
    if snapshot.get("maxrss_mib") is not None:
        parts.append(f"host_peak={_format_mib(snapshot.get('maxrss_mib'))}")
    cupy = snapshot.get("cupy")
    if isinstance(cupy, dict):
        parts.append(
            "cupy_pool="
            f"{_format_mib(cupy.get('pool_used_mib'))}/"
            f"{_format_mib(cupy.get('pool_total_mib'))}"
        )
    return " ".join(parts) if parts else "n/a"


def _format_mib(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.1f} MiB"


def _initialize_jax_distributed_from_environment() -> dict[str, Any]:
    config = _resolve_jax_distributed_config()
    import jax

    jax.distributed.initialize(
        coordinator_address=config["coordinator_address"],
        coordinator_bind_address=config["coordinator_bind_address"],
        num_processes=config["num_processes"],
        process_id=config["process_id"],
        local_device_ids=config["local_device_ids"],
    )
    return config


def _shutdown_jax_distributed() -> None:
    import jax

    try:
        from jax.experimental import multihost_utils

        print("[initial-restart] synchronizing before jax distributed shutdown...", flush=True)
        multihost_utils.sync_global_devices("initial_restart_done")
        print("[initial-restart] shutdown barrier complete", flush=True)
    except Exception as exc:  # pragma: no cover - shutdown diagnostics only
        print(f"[initial-restart] shutdown barrier failed: {exc!r}", flush=True)
    jax.distributed.shutdown()


def _resolve_jax_distributed_config() -> dict[str, Any]:
    port = _resolve_coordinator_port()
    coordinator = os.environ.get("GENEJAX_JAX_COORDINATOR_ADDRESS")
    bind = os.environ.get("GENEJAX_JAX_COORDINATOR_BIND_ADDRESS")
    num_processes = _first_int_env(("GENEJAX_JAX_NUM_PROCESSES", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE"))
    process_id = _first_int_env(("GENEJAX_JAX_PROCESS_ID", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK"))
    if num_processes is None:
        raise ValueError("--jax-distributed requires SLURM_NTASKS or GENEJAX_JAX_NUM_PROCESSES")
    if process_id is None:
        raise ValueError("--jax-distributed requires SLURM_PROCID or GENEJAX_JAX_PROCESS_ID")
    if coordinator is None:
        host = os.environ.get("GENEJAX_JAX_COORDINATOR_HOST") or _slurm_first_hostname()
        if host is None:
            raise ValueError(
                "--jax-distributed requires SLURM_JOB_NODELIST or "
                "GENEJAX_JAX_COORDINATOR_ADDRESS/GENEJAX_JAX_COORDINATOR_HOST"
            )
        coordinator = f"{host}:{port}"
    if bind is None:
        bind = coordinator
    return {
        "coordinator_address": coordinator,
        "coordinator_bind_address": bind,
        "num_processes": int(num_processes),
        "process_id": int(process_id),
        "local_device_ids": _resolve_local_device_ids(),
    }


def _resolve_coordinator_port() -> int:
    explicit = os.environ.get("GENEJAX_JAX_COORDINATOR_PORT")
    if explicit:
        return int(explicit)
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    if slurm_job_id:
        try:
            return 20000 + (int(slurm_job_id) % 20000)
        except ValueError:
            pass
    return 28991


def _resolve_local_device_ids() -> list[int] | None:
    explicit = os.environ.get("GENEJAX_JAX_LOCAL_DEVICE_IDS")
    if explicit:
        return [int(item) for item in explicit.split(",") if item.strip()]
    return None


def _slurm_first_hostname() -> str | None:
    nodelist = os.environ.get("SLURM_JOB_NODELIST")
    if not nodelist:
        return None
    try:
        import subprocess

        result = subprocess.run(
            ["scontrol", "show", "hostnames", nodelist],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return nodelist
    if result.returncode != 0:
        return nodelist
    for line in result.stdout.splitlines():
        host = line.strip()
        if host:
            return host
    return nodelist


def _first_int_env(keys: tuple[str, ...]) -> int | None:
    for key in keys:
        value = os.environ.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except ValueError:
            continue
    return None
