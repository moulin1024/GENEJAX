#!/usr/bin/env python
"""Benchmark phi-sharded RK4 timesteps from sharded initial restart files."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from genejax.io.params import read_run_config  # noqa: E402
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
    make_stage_fused_phi_sharded_runner,
    rk4_step_phi_sharded_spmd,
    solve_fields_for_state_phi_sharded_spmd,
)
from genejax.jax.phi_sharding import PHI_STATIC_RHS_HALO_WIDTH  # noqa: E402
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
    parser.add_argument("--spline-backend", choices=("scipy", "parallax-numpy"), default="parallax-numpy")
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument(
        "--field-solver",
        choices=("multigrid",),
        default="multigrid",
    )
    parser.add_argument("--n-levels", type=int, default=None, help="Override params_mesh.n_levels for GMG solves.")
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    parser.add_argument("--iterative-atol", type=float, default=1.0e-12)
    parser.add_argument("--iterative-maxiter", type=int, default=15)
    parser.add_argument("--gmg-preconditioner-precision", choices=("fp64", "fp32"), default="fp32")
    parser.add_argument("--phi-partitions", type=int, default=None)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--timed-steps", type=int, default=5)
    parser.add_argument(
        "--step-mode",
        choices=("stage-fused", "stage-fused-lowmem", "jit", "eager"),
        default="stage-fused",
        help=(
            "Use stage-fused kernels, low-memory stage-fused kernels, "
            "one compiled timestep executable, or the Python timestep wrapper."
        ),
    )
    parser.add_argument(
        "--precompile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Precompile stage-fused timestep kernels before warmup/timed measurements.",
    )
    parser.add_argument(
        "--step-diagnostics",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Collect full per-step solver diagnostics; disabled by default for cleaner timing.",
    )
    parser.add_argument(
        "--comm-benchmark",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run an isolated phi halo ppermute benchmark matching static RHS communication.",
    )
    parser.add_argument("--comm-warmup", type=int, default=3, help="Warmup iterations for --comm-benchmark.")
    parser.add_argument("--comm-iterations", type=int, default=10, help="Timed iterations for --comm-benchmark.")
    parser.add_argument("--coordinator-port", type=int, default=None)
    parser.add_argument("--skip-distributed", action="store_true")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    parser.add_argument("--print-shards", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if int(args.warmup_steps) < 0:
        raise ValueError(f"warmup_steps must be non-negative; got {args.warmup_steps}")
    if int(args.timed_steps) <= 0:
        raise ValueError(f"timed_steps must be positive; got {args.timed_steps}")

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
        print("[phi-bench] starting phi-sharded timestep benchmark", flush=True)
        print(f"[phi-bench] params: {params_path}", flush=True)
        print(f"[phi-bench] mesh: {mesh_path}", flush=True)
        print(f"[phi-bench] equilibrium: {equilibrium_path}", flush=True)
        print(f"[phi-bench] sharded restart dir: {args.sharded_restart_dir}", flush=True)
        print(f"[phi-bench] warmup_steps: {args.warmup_steps}", flush=True)
        print(f"[phi-bench] timed_steps: {args.timed_steps}", flush=True)
        print(f"[phi-bench] device backend hint: {device_backend_hint}", flush=True)
        print(f"[phi-bench] jax backend: {jax.default_backend()}", flush=True)
        print(f"[phi-bench] process: {process_summary()}", flush=True)
        if distributed_config is not None:
            print(f"[phi-bench] distributed: {asdict(distributed_config)}", flush=True)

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
        print(f"[phi-bench] phi_partitions: {phi_partitions}", flush=True)
        print(f"[phi-bench] f sharding: {state.f.sharding}", flush=True)
        print(f"[phi-bench] addressable phi shards: {len(shards)}", flush=True)
        print(
            "[phi-bench] shapes: "
            f"f={tuple(int(x) for x in state.f.shape)} "
            f"phi={tuple(int(x) for x in state.phi.shape)} "
            f"local_f={tuple(int(x) for x in state.f.addressable_shards[0].data.shape)} "
            f"local_phi={tuple(int(x) for x in state.phi.addressable_shards[0].data.shape)}",
            flush=True,
        )
        print(f"[phi-bench] GMG config: {_gmg_config_report(static)}", flush=True)
        print(f"[phi-bench] step_mode: {args.step_mode}", flush=True)
        print(f"[phi-bench] step_diagnostics: {args.step_diagnostics}", flush=True)
        print(f"[phi-bench] comm_benchmark: {args.comm_benchmark}", flush=True)

        step_fn = _make_step_fn(
            static,
            phi_mesh,
            solver_state,
            step_mode=str(args.step_mode),
            collect_diagnostics=bool(args.step_diagnostics),
        )

        _sync_global("phi_bench_before_initial_field_solve")
        initial_solve_t0 = perf_counter()
        state, initial_solve_diag = solve_fields_for_state_phi_sharded_spmd(state, static, solver_state, phi_mesh)
        _block((state, initial_solve_diag))
        initial_solve_s = perf_counter() - initial_solve_t0
        print(f"[phi-bench] initial field solve elapsed: {initial_solve_s:.6f}s", flush=True)

        comm_report = None
        if bool(args.comm_benchmark):
            comm_report = _benchmark_phi_halo_comm(
                state,
                phi_mesh,
                warmup=int(args.comm_warmup),
                iterations=int(args.comm_iterations),
            )
            print(f"[phi-bench] static RHS halo comm summary: {comm_report['summary']}", flush=True)

        precompile_s = 0.0
        if bool(args.precompile) and hasattr(step_fn, "precompile"):
            _sync_global("phi_bench_precompile_start")
            precompile_t0 = perf_counter()
            step_fn.precompile(state, progress=_precompile_progress)
            _sync_global("phi_bench_precompile_done")
            precompile_s = perf_counter() - precompile_t0
            print(f"[phi-bench] precompile elapsed: {precompile_s:.6f}s", flush=True)

        warmup_reports = []
        for step_index in range(int(args.warmup_steps)):
            _sync_global(f"phi_bench_warmup_{step_index}_start")
            t0 = perf_counter()
            state, diagnostics = step_fn(state)
            _block((state, diagnostics))
            elapsed = perf_counter() - t0
            report = {
                "step": step_index + 1,
                "elapsed_s": elapsed,
            }
            if bool(args.step_diagnostics):
                report["diagnostics"] = step_diagnostics_to_dict(diagnostics)
            warmup_reports.append(report)
            print(f"[phi-bench] warmup step {step_index + 1} elapsed: {elapsed:.6f}s", flush=True)

        timed_reports = []
        for step_index in range(int(args.timed_steps)):
            _sync_global(f"phi_bench_timed_{step_index}_start")
            t0 = perf_counter()
            state, diagnostics = step_fn(state)
            _block((state, diagnostics))
            elapsed = perf_counter() - t0
            report = {
                "step": step_index + 1,
                "elapsed_s": elapsed,
            }
            if bool(args.step_diagnostics):
                report["diagnostics"] = step_diagnostics_to_dict(diagnostics)
            timed_reports.append(report)
            print(f"[phi-bench] timed step {step_index + 1} elapsed: {elapsed:.6f}s", flush=True)

        timed_values = [float(item["elapsed_s"]) for item in timed_reports]
        shard_reports = []
        all_finite = True
        for shard in shards:
            finite = _state_slice_finite(state, shard.start, shard.stop)
            report: dict[str, Any] = {
                **asdict(shard),
                "f_shape": list(state.f[shard.start : shard.stop].shape),
                "phi_shape": list(state.phi[shard.start : shard.stop].shape),
                "finite": finite,
            }
            shard_reports.append(report)
            all_finite = all_finite and bool(finite)
            if args.print_shards:
                print(f"[phi-bench]   final shard report: {report}", flush=True)

        timing_summary = {
            "count": len(timed_values),
            "mean_s": float(mean(timed_values)),
            "median_s": float(median(timed_values)),
            "min_s": float(min(timed_values)),
            "max_s": float(max(timed_values)),
        }
        print(f"[phi-bench] timed summary: {timing_summary}", flush=True)

        output = {
            "schema": "genejax.phi_shard_timestep_benchmark.v1",
            "params": str(params_path),
            "mesh": str(mesh_path),
            "equilibrium": str(equilibrium_path),
            "sharded_restart_dir": str(args.sharded_restart_dir),
            "device_backend_hint": device_backend_hint,
            "process": process_summary(),
            "distributed": None if distributed_config is None else asdict(distributed_config),
            "phi_partitions": phi_partitions,
            "warmup_steps": int(args.warmup_steps),
            "timed_steps": int(args.timed_steps),
            "step_mode": str(args.step_mode),
            "step_diagnostics": bool(args.step_diagnostics),
            "comm_benchmark": comm_report,
            "shapes": {
                "f": [int(x) for x in state.f.shape],
                "phi": [int(x) for x in state.phi.shape],
                "local_f": [int(x) for x in state.f.addressable_shards[0].data.shape],
                "local_phi": [int(x) for x in state.phi.addressable_shards[0].data.shape],
            },
            "gmg_config": _gmg_config_report(static),
            "n_levels": int(static.field_solver_arrays.get("gmg_n_levels", 1)),
            "setup_s": setup_s,
            "initial_field_solve_s": initial_solve_s,
            "precompile_s": precompile_s,
            "initial_field_solve": solve_diagnostics_to_dict(initial_solve_diag),
            "warmup": warmup_reports,
            "timed": timed_reports,
            "timing_summary": timing_summary,
            "shards": shard_reports,
            "all_finite": all_finite,
        }
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(_json_safe(output), indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"[phi-bench] wrote: {args.output}", flush=True)
        return 0 if all_finite else 1
    finally:
        if distributed_initialized:
            shutdown_jax_distributed(barrier_name="phi_shard_timestep_benchmark_done")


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


def _make_step_fn(static, phi_mesh, solver_state, *, step_mode: str, collect_diagnostics: bool):
    if step_mode in {"stage-fused", "stage-fused-lowmem"}:
        lowmem = step_mode == "stage-fused-lowmem"
        runner = make_stage_fused_phi_sharded_runner(
            static,
            phi_mesh,
            solver_state=solver_state,
            block_between_stages=lowmem,
            split_accumulate=lowmem,
            collect_diagnostics=collect_diagnostics,
        )
        def step(state):
            return runner(state, n_steps=1)

        step.precompile = runner.precompile
        return step
    if step_mode == "eager":
        return lambda state: rk4_step_phi_sharded_spmd(
            state,
            static,
            phi_mesh,
            solver_state=solver_state,
            collect_diagnostics=collect_diagnostics,
        )
    if step_mode != "jit":
        raise ValueError(f"unknown step_mode: {step_mode!r}")

    import jax

    return jax.jit(
        lambda state: rk4_step_phi_sharded_spmd(
            state,
            static,
            phi_mesh,
            solver_state=solver_state,
            collect_diagnostics=collect_diagnostics,
        )
    )


def _benchmark_phi_halo_comm(
    state: JaxState,
    mesh,
    *,
    warmup: int,
    iterations: int,
) -> dict[str, Any]:
    if warmup < 0:
        raise ValueError(f"comm warmup must be non-negative; got {warmup}")
    if iterations <= 0:
        raise ValueError(f"comm iterations must be positive; got {iterations}")
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.sharding import PartitionSpec as P

    phi_partitions = int(mesh.shape["phi"])
    halo = int(PHI_STATIC_RHS_HALO_WIDTH)
    if phi_partitions <= 1:
        return {
            "schema": "genejax.phi_shard_halo_comm_benchmark.v1",
            "enabled": False,
            "reason": "phi_partitions <= 1",
            "phi_partitions": phi_partitions,
        }
    n_phi = int(state.f.shape[0])
    if n_phi % phi_partitions != 0:
        raise ValueError(
            f"comm benchmark requires n_phi divisible by phi_partitions; "
            f"got n_phi={n_phi}, phi_partitions={phi_partitions}"
        )
    local_size = n_phi // phi_partitions
    if local_size < halo:
        raise ValueError(f"comm benchmark requires local_size >= {halo}; got {local_size}")

    prev_perm = tuple((source, (source + 1) % phi_partitions) for source in range(phi_partitions))
    next_perm = tuple((source, (source - 1) % phi_partitions) for source in range(phi_partitions))

    @jax.jit
    @jax.shard_map(
        mesh=mesh,
        in_specs=(
            P("phi", None, None, None, None),
            P("phi", None),
            P("phi", None),
            P("phi", None),
        ),
        out_specs=P("phi"),
        axis_names={"phi"},
    )
    def halo_comm_probe(f_local, phi_local, apar_local, bpar_local):
        arrays = (f_local, phi_local, apar_local, bpar_local)
        prev_halos = lax.ppermute(tuple(array[-halo:] for array in arrays), axis_name="phi", perm=prev_perm)
        next_halos = lax.ppermute(tuple(array[:halo] for array in arrays), axis_name="phi", perm=next_perm)
        checksum = jnp.asarray(0.0, dtype=f_local.dtype)
        for prev_halo, next_halo in zip(prev_halos, next_halos, strict=True):
            checksum = checksum + jnp.sum(prev_halo) + jnp.sum(next_halo)
        return jnp.asarray([checksum], dtype=f_local.dtype)

    bytes_per_iteration = _static_rhs_halo_exchange_bytes(state, phi_partitions=phi_partitions, halo=halo)
    print(
        "[phi-bench] static RHS halo comm benchmark: "
        f"warmup={warmup} iterations={iterations} bytes_per_iter={bytes_per_iteration}",
        flush=True,
    )
    _sync_global("phi_bench_comm_compile_start")
    compiled = halo_comm_probe.lower(state.f, state.phi, state.apar, state.bpar).compile()
    _sync_global("phi_bench_comm_compile_done")

    warmup_times = []
    for index in range(warmup):
        _sync_global(f"phi_bench_comm_warmup_{index}_start")
        t0 = perf_counter()
        out = compiled(state.f, state.phi, state.apar, state.bpar)
        _block(out)
        elapsed = perf_counter() - t0
        warmup_times.append(elapsed)
        print(f"[phi-bench] comm warmup {index + 1} elapsed: {elapsed:.6f}s", flush=True)

    timed = []
    for index in range(iterations):
        _sync_global(f"phi_bench_comm_timed_{index}_start")
        t0 = perf_counter()
        out = compiled(state.f, state.phi, state.apar, state.bpar)
        _block(out)
        elapsed = perf_counter() - t0
        timed.append(elapsed)
        print(f"[phi-bench] comm timed {index + 1} elapsed: {elapsed:.6f}s", flush=True)

    bandwidth_values = [
        float(bytes_per_iteration) / seconds / (1024.0**3)
        for seconds in timed
        if seconds > 0.0
    ]
    summary = {
        "count": len(timed),
        "mean_s": float(mean(timed)),
        "median_s": float(median(timed)),
        "min_s": float(min(timed)),
        "max_s": float(max(timed)),
        "bytes_per_iteration": int(bytes_per_iteration),
        "mean_effective_gib_per_s": float(mean(bandwidth_values)) if bandwidth_values else 0.0,
    }
    return {
        "schema": "genejax.phi_shard_halo_comm_benchmark.v1",
        "enabled": True,
        "phi_partitions": phi_partitions,
        "halo_width": halo,
        "local_phi": local_size,
        "arrays": ("f", "phi", "apar", "bpar"),
        "warmup": [{"iteration": index + 1, "elapsed_s": value} for index, value in enumerate(warmup_times)],
        "timed": [{"iteration": index + 1, "elapsed_s": value} for index, value in enumerate(timed)],
        "summary": summary,
        "note": (
            "Isolated ppermute+local checksum benchmark for static RHS phi halos. "
            "Full timestep communication may be scheduled together with computation by XLA."
        ),
    }


def _static_rhs_halo_exchange_bytes(state: JaxState, *, phi_partitions: int, halo: int) -> int:
    local_f = int(np.prod(state.f.shape[1:])) * halo
    local_field = int(state.phi.shape[1]) * halo
    elements_per_direction_per_shard = local_f + 3 * local_field
    directions = 2
    bytes_per_element = np.dtype(np.float64).itemsize
    return int(phi_partitions * directions * elements_per_direction_per_shard * bytes_per_element)


def _gmg_config_report(static) -> dict[str, Any]:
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


def _precompile_progress(event: str, name: str, index: int, total: int) -> None:
    if total:
        print(f"[phi-bench] precompile {event}: {name} {index}/{total}", flush=True)
        return
    print(f"[phi-bench] precompile {event}: {name}", flush=True)


def _sync_global(name: str) -> None:
    try:
        import jax

        if int(jax.process_count()) <= 1:
            return
        from jax.experimental import multihost_utils

        multihost_utils.sync_global_devices(name)
    except Exception as exc:  # pragma: no cover - best-effort benchmark alignment
        print(f"[phi-bench] sync {name!r} failed: {exc!r}", flush=True)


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
