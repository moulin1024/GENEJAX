#!/usr/bin/env python
"""Benchmark refactor distributed timesteps via JAX distributed.

TWO MODES
---------
Local mode (default):
    Spawns 4 subprocesses via multiprocessing.  Works on a single machine with
    1-4 CPU cores or 1-4 GPUs.  The script acts as both launcher and worker.

    python tools/run_refactor_distributed_4rank.py --n-timesteps 1 --overwrite
    python tools/run_refactor_distributed_4rank.py --platform gpu --n-timesteps 1

Cluster mode (--cluster, or any SLURM/MPI env variable present):
    The script IS the worker.  The job scheduler (srun, mpirun, ...) launches
    one copy per rank.  Rank/coordinator are read from environment variables.
    The process count is taken from the scheduler, so this mode is not limited
    to 4 ranks despite the historical filename.

    # SLURM sbatch script:
    #   #SBATCH --nodes=1
    #   #SBATCH --ntasks=4
    #   #SBATCH --gres=gpu:4
    #   srun python tools/run_refactor_distributed_4rank.py --cluster \\
    #        --warmup-steps 1 --n-timesteps 10 --output-dir audit/output/refactor-phi

Timing
------
Setup, initial field solve, JAX compile/lowering, and warmup are excluded from
the reported timed step average.  --warmup-steps controls untimed warmup;
--n-timesteps controls the number of timed steps.

Environment variables (cluster mode)
--------------------------------------
GENEJAX_JAX_COORDINATOR_ADDRESS   host:port  (explicit override)
GENEJAX_JAX_COORDINATOR_HOST      hostname   (port derived separately)
GENEJAX_JAX_COORDINATOR_PORT      port       (default 29500)
GENEJAX_JAX_NUM_PROCESSES         total ranks (fallback: SLURM_NTASKS, OMPI_COMM_WORLD_SIZE)
GENEJAX_JAX_PROCESS_ID            this rank  (fallback: SLURM_PROCID, OMPI_COMM_WORLD_RANK)
GENEJAX_JAX_LOCAL_DEVICE_IDS      comma-separated GPU ids visible to this rank
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REFACTOR_SRC = ROOT / "refactor" / "src"

NUM_PROCESSES = 4
DEFAULT_COORDINATOR_PORT = 29500
DEFAULT_AUDIT_CASE = ROOT / "data" / "audit_ref" / "default"
DEFAULT_OUTPUT_DIR = ROOT / "audit" / "output" / "refactor-4rank-phi"


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--params", type=Path, default=DEFAULT_AUDIT_CASE / "params_in.txt")
    parser.add_argument("--mesh", type=Path, default=DEFAULT_AUDIT_CASE / "mesh.nc")
    parser.add_argument("--equilibrium", type=Path, default=DEFAULT_AUDIT_CASE / "TCV-X21.nc")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--field-solver", choices=("direct", "gmg"), default="gmg")
    parser.add_argument(
        "--sharding",
        choices=("phi", "v_parallel", "vp", "mu", "species", "sp"),
        default="phi",
        help="Distribution axis to shard across JAX processes.",
    )
    parser.add_argument(
        "--field-solve-distribution",
        choices=("source_reduce", "owner_broadcast", "equation_split"),
        default="source_reduce",
        help="Distributed field-solve mode. JAX distributed v1 supports source_reduce only.",
    )
    parser.add_argument(
        "--output-distribution",
        choices=("auto", "sharded", "global"),
        default="auto",
        help="Distribution checkpoint mode. JAX distributed auto resolves to sharded.",
    )
    parser.add_argument(
        "--preconditioner-precision",
        choices=("fp32", "fp64"),
        default="fp32",
        dest="gmg_preconditioner_precision",
    )
    parser.add_argument(
        "--n-timesteps",
        type=int,
        default=None,
        help=(
            "Override timed n_timesteps from params (default: use the value in "
            "params_in.txt).  Warmup steps are controlled separately by "
            "--warmup-steps and are excluded from timed averages."
        ),
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=1,
        help="Number of untimed warmup steps to run after setup/JIT lowering (default: 1).",
    )
    parser.add_argument(
        "--platform",
        choices=("cpu", "gpu"),
        default="cpu",
        help="JAX backend.  Use 'gpu' on CUDA nodes (default: cpu).",
    )
    parser.add_argument(
        "--coordinator-port",
        type=int,
        default=DEFAULT_COORDINATOR_PORT,
        help="TCP port for the JAX coordinator (local mode only).",
    )
    parser.add_argument(
        "--cluster",
        action="store_true",
        help=(
            "Run as a single worker process; rank and coordinator come from "
            "environment variables (SLURM / MPI / GENEJAX_JAX_*).  "
            "Implied automatically when SLURM_PROCID or OMPI_COMM_WORLD_RANK "
            "are set."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove existing --output-dir before running (local mode only).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Worker — one per rank, entered both from multiprocessing and from srun
# ---------------------------------------------------------------------------

def _worker(
    rank: int,
    coordinator_address: str,
    num_processes: int,
    params: Path,
    mesh: Path,
    equilibrium: Path,
    output_dir: Path,
    field_solver: str,
    sharding: str,
    field_solve_distribution: str,
    output_distribution: str,
    gmg_preconditioner_precision: str,
    n_timesteps_override: int | None,
    warmup_steps: int,
    platform: str,
    local_device_ids: tuple[int, ...] | None = None,
    result_queue: multiprocessing.Queue | None = None,
) -> int:
    """Entry point for each distributed rank.  Returns 0 on success, 1 on error.

    MUST initialize JAX distributed before touching any JAX API.
    """
    # --- platform / GPU binding ---
    os.environ["JAX_ENABLE_X64"] = "1"
    if platform == "gpu":
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
        # CUDA_VISIBLE_DEVICES may already be set by the sbatch launcher (e.g.
        # CUDA_VISIBLE_DEVICES=${SLURM_LOCALID}).  If not, set it from local_device_ids.
        # Either way, after the restriction only one GPU is visible → tell JAX device 0.
        if "CUDA_VISIBLE_DEVICES" not in os.environ and local_device_ids is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(d) for d in local_device_ids)
        # After CUDA_VISIBLE_DEVICES the process sees exactly one GPU as local device 0.
        jax_local_device_ids: tuple[int, ...] | None = (0,) if platform == "gpu" else None
    else:
        os.environ["JAX_PLATFORMS"] = "cpu"
        jax_local_device_ids = None

    if rank != 0:
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

    if str(REFACTOR_SRC) not in sys.path:
        sys.path.insert(0, str(REFACTOR_SRC))

    try:
        from genejax_refactor.backend.jax_process import initialize_jax_distributed
        initialize_jax_distributed(
            coordinator_address=coordinator_address,
            num_processes=num_processes,
            process_id=rank,
            local_device_ids=jax_local_device_ids,
        )

        import jax

        prefix = f"[rank {rank}/{num_processes}]"
        print(
            f"{prefix} up — "
            f"backend={jax.default_backend()} "
            f"local_devices={jax.local_devices()}",
            flush=True,
        )

        from dataclasses import replace

        import numpy as np

        from genejax_refactor.workflows import (
            RunRequest,
        )
        from genejax_refactor.workflows.execution import (
            build_step_context,
            runtime_context_for_request,
            runtime_layout_for_request,
            solve_initial_fields_for_runtime_state,
        )
        from genejax_refactor.workflows.initial_state import allocate_initial_state_from_request
        from genejax_refactor.workflows.static_model import build_static_model_from_request

        request = RunRequest.from_paths(
            params,
            mesh=mesh,
            equilibrium=equilibrium,
            output_dir=output_dir,
            field_solver=field_solver,
            field_solve_distribution=field_solve_distribution,
            output_distribution=output_distribution,
            gmg_preconditioner_precision=gmg_preconditioner_precision,
            sharding=sharding,
            distributed_backend="jax",
            jax_mode="distributed",
            jax_coordinator_address=coordinator_address,
        )

        if n_timesteps_override is not None:
            request = replace(
                request,
                run=replace(
                    request.run,
                    time_loop=replace(request.run.time_loop, n_timesteps=n_timesteps_override),
                ),
            )

        if rank == 0:
            print(
                f"{prefix} n_timesteps={request.n_timesteps} "
                f"field_solver={request.field_solver} "
                f"field_solve_distribution={request.field_solve_distribution} "
                f"sharding={request.sharding}",
                flush=True,
            )

        if int(request.n_timesteps) <= 0:
            raise ValueError(f"n_timesteps must be positive for timing; got {request.n_timesteps}")
        if int(warmup_steps) < 0:
            raise ValueError(f"warmup_steps must be non-negative; got {warmup_steps}")

        _sync_global("distributed_refactor_setup_start")
        setup_t0 = time.perf_counter()
        static_model = build_static_model_from_request(request)
        runtime_context = runtime_context_for_request(request, static_model)
        initial_state = allocate_initial_state_from_request(
            request,
            static_model,
            layout_builder=runtime_layout_for_request,
            process_context=runtime_context.process_context,
        )
        initial_state = solve_initial_fields_for_runtime_state(
            request,
            static_model,
            initial_state,
            runtime_context=runtime_context,
        )
        step_context = build_step_context(
            request,
            static_model=static_model,
            initial_state=initial_state,
        )
        state = step_context.state
        _block_until_ready(state)
        _sync_global("distributed_refactor_setup_done")
        setup_elapsed = time.perf_counter() - setup_t0
        print(f"{prefix} setup+initial_solve elapsed {setup_elapsed:.2f}s", flush=True)

        warmup_times: list[float] = []
        for step_index in range(int(warmup_steps)):
            _sync_global(f"distributed_refactor_warmup_{step_index}_start")
            t0 = time.perf_counter()
            step_result = step_context.step_function(step_context.plan, state)
            _block_until_ready(step_result.state)
            elapsed = time.perf_counter() - t0
            state = step_result.state
            warmup_times.append(elapsed)
            print(f"{prefix} warmup step {step_index + 1} elapsed {elapsed:.6f}s", flush=True)

        timed_times: list[float] = []
        print(f"{prefix} timing {request.n_timesteps} step(s) ...", flush=True)
        for step_index in range(int(request.n_timesteps)):
            _sync_global(f"distributed_refactor_timed_{step_index}_start")
            t0 = time.perf_counter()
            step_result = step_context.step_function(step_context.plan, state)
            _block_until_ready(step_result.state)
            elapsed = time.perf_counter() - t0
            state = step_result.state
            timed_times.append(elapsed)
            print(f"{prefix} timed step {step_index + 1} elapsed {elapsed:.6f}s", flush=True)
        _sync_global("distributed_refactor_timing_done")

        timed_total = float(sum(timed_times))
        timed_mean = timed_total / float(len(timed_times))
        timed_min = float(min(timed_times))
        timed_max = float(max(timed_times))
        warmup_total = float(sum(warmup_times))
        global_summary = _global_timing_summary(
            np.asarray([timed_mean, timed_total, timed_min, timed_max], dtype=np.float64),
            process_count=num_processes,
        )
        print(
            f"{prefix} timed avg {timed_mean:.6f}s/step "
            f"(total {timed_total:.6f}s over {len(timed_times)} step(s); "
            f"warmup excluded)",
            flush=True,
        )
        if rank == 0:
            print(
                f"{prefix} global rank mean step avg {global_summary['rank_mean_step_s']:.6f}s; "
                f"slowest rank avg {global_summary['rank_max_step_s']:.6f}s",
                flush=True,
            )

        result_data: dict[str, Any] = {
            "rank": rank,
            "setup_initial_solve_s": round(setup_elapsed, 6),
            "warmup_steps": int(warmup_steps),
            "warmup_total_s": round(warmup_total, 6),
            "timed_steps": int(request.n_timesteps),
            "timed_total_s": round(timed_total, 6),
            "timed_mean_step_s": round(timed_mean, 6),
            "timed_min_step_s": round(timed_min, 6),
            "timed_max_step_s": round(timed_max, 6),
        }
        if rank == 0:
            result_data.update({
                "final_step": int(state.step),
                "step_count": int(request.n_timesteps),
                "output_dir": str(output_dir),
                "global_timing_summary": global_summary,
            })
            output_dir.mkdir(parents=True, exist_ok=True)
            report_path = output_dir / "distributed_step_timing_rank0.json"
            report_path.write_text(json.dumps(result_data, indent=2) + "\n", encoding="utf-8")
            print(f"{prefix} timing report: {report_path}", flush=True)
        if result_queue is not None:
            result_queue.put(("ok", result_data))
        return 0

    except Exception as exc:
        import traceback
        tb = traceback.format_exc()
        print(f"[rank {rank}] FAILED: {exc!r}\n{tb}", flush=True)
        if result_queue is not None:
            result_queue.put(("error", {"rank": rank, "error": str(exc), "traceback": tb}))
        return 1


def _sync_global(name: str) -> None:
    """Best-effort process barrier for distributed benchmark alignment."""

    try:
        import jax

        if int(jax.process_count()) <= 1:
            return
        from jax.experimental import multihost_utils

        multihost_utils.sync_global_devices(name)
    except Exception as exc:  # pragma: no cover - best-effort timing alignment
        print(f"[sync] {name!r} failed: {exc!r}", flush=True)


def _block_until_ready(value: Any, *, path: str = "value") -> None:
    """Synchronize all JAX array leaves in a potentially nested result."""

    from dataclasses import fields, is_dataclass

    if hasattr(value, "block_until_ready"):
        try:
            value.block_until_ready()
        except Exception:
            print(f"[block_until_ready] failed at {path}", flush=True)
            raise
        return
    if isinstance(value, dict):
        for key, item in value.items():
            _block_until_ready(item, path=f"{path}.{key}")
        return
    if isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _block_until_ready(item, path=f"{path}[{index}]")
        return
    if is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            _block_until_ready(getattr(value, field.name), path=f"{path}.{field.name}")


def _global_timing_summary(local_values, *, process_count: int) -> dict[str, float]:
    """Aggregate [mean, total, min, max] timing values across JAX processes."""

    import numpy as np

    values = np.asarray(local_values, dtype=np.float64)
    if int(process_count) <= 1:
        per_rank = values[None, :]
    else:
        try:
            from jax.experimental import multihost_utils

            gathered = multihost_utils.process_allgather(values, tiled=False)
            per_rank = np.asarray(gathered, dtype=np.float64)
        except Exception as exc:  # pragma: no cover - best-effort benchmark summary
            print(f"[timing] process_allgather failed: {exc!r}", flush=True)
            per_rank = values[None, :]
    per_rank = np.reshape(per_rank, (-1, 4))
    rank_means = per_rank[:, 0]
    rank_totals = per_rank[:, 1]
    rank_mins = per_rank[:, 2]
    rank_maxes = per_rank[:, 3]
    return {
        "rank_count": int(per_rank.shape[0]),
        "rank_mean_step_s": float(np.mean(rank_means)),
        "rank_min_step_s": float(np.min(rank_means)),
        "rank_max_step_s": float(np.max(rank_means)),
        "rank_mean_total_s": float(np.mean(rank_totals)),
        "rank_max_total_s": float(np.max(rank_totals)),
        "fastest_single_step_s": float(np.min(rank_mins)),
        "slowest_single_step_s": float(np.max(rank_maxes)),
    }


# ---------------------------------------------------------------------------
# Cluster mode — read rank / coordinator from scheduler environment
# ---------------------------------------------------------------------------

def _is_cluster_environment() -> bool:
    """Return True when scheduler environment variables are already set."""
    return any(
        os.environ.get(k)
        for k in ("SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK")
    )


def _resolve_cluster_config(port: int) -> dict[str, Any]:
    """Derive JAX distributed settings from scheduler environment."""

    def _first_int(*keys: str) -> int | None:
        for k in keys:
            v = os.environ.get(k)
            if v is not None:
                try:
                    return int(v)
                except ValueError:
                    continue
        return None

    rank = _first_int(
        "GENEJAX_JAX_PROCESS_ID", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK",
    )
    num_processes = _first_int(
        "GENEJAX_JAX_NUM_PROCESSES", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE",
    )
    if rank is None:
        raise RuntimeError(
            "Cluster mode: cannot determine process rank. "
            "Set GENEJAX_JAX_PROCESS_ID or run under SLURM/MPI."
        )
    if num_processes is None:
        raise RuntimeError(
            "Cluster mode: cannot determine process count. "
            "Set GENEJAX_JAX_NUM_PROCESSES or run under SLURM/MPI."
        )

    coordinator = os.environ.get("GENEJAX_JAX_COORDINATOR_ADDRESS")
    if coordinator is None:
        host = os.environ.get("GENEJAX_JAX_COORDINATOR_HOST") or _slurm_first_hostname()
        if host is None:
            raise RuntimeError(
                "Cluster mode: cannot determine coordinator address. "
                "Set GENEJAX_JAX_COORDINATOR_ADDRESS or GENEJAX_JAX_COORDINATOR_HOST."
            )
        selected_port = int(os.environ.get("GENEJAX_JAX_COORDINATOR_PORT", port))
        coordinator = f"{host}:{selected_port}"

    local_device_ids_str = os.environ.get("GENEJAX_JAX_LOCAL_DEVICE_IDS")
    local_device_ids = (
        tuple(int(x) for x in local_device_ids_str.split(",") if x.strip())
        if local_device_ids_str
        else None
    )

    return {
        "rank": int(rank),
        "num_processes": int(num_processes),
        "coordinator_address": coordinator,
        "local_device_ids": local_device_ids,
    }


def _slurm_first_hostname() -> str | None:
    nodelist = os.environ.get("SLURM_JOB_NODELIST")
    if not nodelist:
        return None
    try:
        result = subprocess.run(
            ["scontrol", "show", "hostnames", nodelist],
            capture_output=True, text=True, check=False,
        )
        for line in result.stdout.splitlines():
            host = line.strip()
            if host:
                return host
    except OSError:
        pass
    return nodelist


# ---------------------------------------------------------------------------
# Local mode — spawn 4 subprocesses on this machine
# ---------------------------------------------------------------------------

def _check_port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _local_device_ids_for_rank(rank: int, platform: str) -> tuple[int, ...] | None:
    """On GPU, pin each rank to its own device (rank i → GPU i)."""
    if platform != "gpu":
        return None
    return (rank,)


def _run_local(args: argparse.Namespace) -> int:
    params = args.params.resolve()
    mesh = args.mesh.resolve()
    equilibrium = args.equilibrium.resolve()
    output_dir = args.output_dir.resolve()

    for path in (params, mesh, equilibrium):
        if not path.exists():
            print(f"[launcher] missing input: {path}", file=sys.stderr)
            return 1

    if args.overwrite and output_dir.exists():
        import shutil
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    coordinator_address = f"127.0.0.1:{args.coordinator_port}"
    if not _check_port_free(args.coordinator_port):
        print(
            f"[launcher] port {args.coordinator_port} in use — "
            "use --coordinator-port to choose another.",
            file=sys.stderr,
        )
        return 1

    print(f"[launcher] mode:         local ({args.platform})", flush=True)
    print(f"[launcher] coordinator:  {coordinator_address}", flush=True)
    print(f"[launcher] params:       {params}", flush=True)
    print(f"[launcher] mesh:         {mesh}", flush=True)
    print(f"[launcher] equilibrium:  {equilibrium}", flush=True)
    print(f"[launcher] output_dir:   {output_dir}", flush=True)
    print(f"[launcher] field_solver: {args.field_solver}", flush=True)
    print(
        f"[launcher] timed steps:  "
        f"{args.n_timesteps if args.n_timesteps is not None else '(from params)'}",
        flush=True,
    )
    print(f"[launcher] warmup steps: {args.warmup_steps}", flush=True)
    print(f"[launcher] spawning {NUM_PROCESSES} worker processes ...\n", flush=True)

    ctx = multiprocessing.get_context("spawn")
    result_queue: multiprocessing.Queue = ctx.Queue()

    common: dict[str, Any] = dict(
        coordinator_address=coordinator_address,
        num_processes=NUM_PROCESSES,
        params=params,
        mesh=mesh,
        equilibrium=equilibrium,
        output_dir=output_dir,
        field_solver=args.field_solver,
        sharding=args.sharding,
        field_solve_distribution=args.field_solve_distribution,
        output_distribution=args.output_distribution,
        gmg_preconditioner_precision=args.gmg_preconditioner_precision,
        n_timesteps_override=args.n_timesteps,
        warmup_steps=args.warmup_steps,
        platform=args.platform,
        result_queue=result_queue,
    )
    processes = [
        ctx.Process(
            target=_worker,
            kwargs={
                "rank": rank,
                "local_device_ids": _local_device_ids_for_rank(rank, args.platform),
                **common,
            },
            name=f"rank-{rank}",
        )
        for rank in range(NUM_PROCESSES)
    ]

    t0_wall = time.perf_counter()
    for p in processes:
        p.start()

    results: list[dict[str, Any]] = []
    for _ in range(NUM_PROCESSES):
        status, data = result_queue.get()
        results.append({"status": status, **data})

    for p in processes:
        p.join()

    wall_elapsed = time.perf_counter() - t0_wall
    failed_procs = [p for p in processes if p.exitcode != 0]
    all_ok = not failed_procs and all(r["status"] == "ok" for r in results)

    primary_report = next(
        (r for r in results if r.get("rank") == 0 and r["status"] == "ok"), None,
    )
    summary: dict[str, Any] = {
        "schema": "genejax_refactor.tools.run_distributed_4rank.v1",
        "mode": "local",
        "platform": args.platform,
        "coordinator_address": coordinator_address,
        "num_processes": NUM_PROCESSES,
        "params": str(params),
        "mesh": str(mesh),
        "equilibrium": str(equilibrium),
        "output_dir": str(output_dir),
        "field_solver": args.field_solver,
        "sharding": args.sharding,
        "field_solve_distribution": args.field_solve_distribution,
        "output_distribution": args.output_distribution,
        "gmg_preconditioner_precision": args.gmg_preconditioner_precision,
        "n_timesteps_override": args.n_timesteps,
        "warmup_steps": args.warmup_steps,
        "wall_elapsed_s": round(wall_elapsed, 4),
        "all_ok": all_ok,
        "primary_report": primary_report,
        "rank_results": sorted(results, key=lambda r: r.get("rank", -1)),
    }
    report_path = output_dir / "distributed_4rank_report.json"
    report_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n[launcher] wall time:   {wall_elapsed:.2f}s", flush=True)
    print(f"[launcher] report:      {report_path}", flush=True)

    if failed_procs:
        print(
            f"[launcher] FAILED — {len(failed_procs)}/{NUM_PROCESSES} rank(s) crashed:",
            file=sys.stderr,
        )
        for p in failed_procs:
            print(f"  {p.name}: exitcode={p.exitcode}", file=sys.stderr)
        return 1

    print(f"[launcher] all {NUM_PROCESSES} ranks OK", flush=True)
    return 0


# ---------------------------------------------------------------------------
# Cluster mode entry point
# ---------------------------------------------------------------------------

def _run_cluster(args: argparse.Namespace) -> int:
    config = _resolve_cluster_config(args.coordinator_port)
    rank = config["rank"]
    num_processes = config["num_processes"]
    coordinator_address = config["coordinator_address"]
    local_device_ids = config["local_device_ids"]

    if rank == 0:
        print(
            f"[cluster] coordinator={coordinator_address} "
            f"num_processes={num_processes} "
            f"platform={args.platform}",
            flush=True,
        )

    return _worker(
        rank=rank,
        coordinator_address=coordinator_address,
        num_processes=num_processes,
        params=args.params.resolve(),
        mesh=args.mesh.resolve(),
        equilibrium=args.equilibrium.resolve(),
        output_dir=args.output_dir.resolve(),
        field_solver=args.field_solver,
        sharding=args.sharding,
        field_solve_distribution=args.field_solve_distribution,
        output_distribution=args.output_distribution,
        gmg_preconditioner_precision=args.gmg_preconditioner_precision,
        n_timesteps_override=args.n_timesteps,
        warmup_steps=args.warmup_steps,
        platform=args.platform,
        local_device_ids=local_device_ids,
        result_queue=None,
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    if args.cluster or _is_cluster_environment():
        return _run_cluster(args)
    return _run_local(args)


if __name__ == "__main__":
    raise SystemExit(main())
