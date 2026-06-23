#!/usr/bin/env python
"""Read one phi-sharded initial shard, solve fields locally, and stop."""

from __future__ import annotations

import argparse
import json
import os
import sys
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
    initialize_jax_distributed_from_environment,
    process_summary,
    shutdown_jax_distributed,
)
from genejax.jax.integrator import make_solver_state, solve_fields_for_state  # noqa: E402
from genejax.workflows.context import build_static_context_from_ref  # noqa: E402
from genejax.workflows.jax_runtime import (  # noqa: E402
    build_jax_static_context,
    read_runtime_sharded_initial_shard,
    runtime_sharded_initial_report,
    runtime_sharded_initial_shard_to_jax_state,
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
    parser.add_argument("--rank", type=int, default=None, help="Rank file to read. Defaults to JAX/process env rank.")
    parser.add_argument("--reference-restart", type=Path, default=None, help="Optional full restart for local-slice comparison.")
    parser.add_argument("--spline-backend", choices=("scipy", "parallax-numpy"), default="parallax-numpy")
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument("--field-solver", choices=("multigrid",), default="multigrid")
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    parser.add_argument("--iterative-atol", type=float, default=1.0e-12)
    parser.add_argument("--iterative-maxiter", type=int, default=15)
    parser.add_argument("--gmg-preconditioner-precision", choices=("fp64", "fp32"), default="fp32")
    parser.add_argument("--coordinator-port", type=int, default=None)
    parser.add_argument("--skip-distributed", action="store_true")
    parser.add_argument("--atol", type=float, default=1.0e-10)
    parser.add_argument("--rtol", type=float, default=1.0e-10)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    params_path = _resolve_params_path(args)
    mesh_path = _resolve_mesh_path(args, params_path)
    equilibrium_path = _resolve_equilibrium_path(args, params_path)
    run = read_run_config(params_path)
    device_backend_hint = _configure_jax_platform_env(run)

    distributed_initialized = False
    distributed_config = None
    if not args.skip_distributed:
        distributed_config = initialize_jax_distributed_from_environment(coordinator_port=args.coordinator_port)
        distributed_initialized = True

    try:
        import jax

        jax.config.update("jax_enable_x64", True)
        rank = _resolve_rank(args.rank)
        print("[phi-field] starting sharded field-solve preflight", flush=True)
        print(f"[phi-field] params: {params_path}", flush=True)
        print(f"[phi-field] mesh: {mesh_path}", flush=True)
        print(f"[phi-field] equilibrium: {equilibrium_path}", flush=True)
        print(f"[phi-field] sharded restart dir: {args.sharded_restart_dir}", flush=True)
        print(f"[phi-field] rank: {rank}", flush=True)
        print(f"[phi-field] device backend hint: {device_backend_hint}", flush=True)
        print(f"[phi-field] jax backend: {jax.default_backend()}", flush=True)
        print(f"[phi-field] process: {process_summary()}", flush=True)
        if distributed_config is not None:
            print(f"[phi-field] distributed: {distributed_config}", flush=True)

        setup_t0 = perf_counter()
        context = build_static_context_from_ref(
            params_path=params_path,
            mesh_path=mesh_path,
            equilibrium_path=equilibrium_path,
            spline_backend=args.spline_backend,
            rk4_substeps=args.rk4_substeps,
        )
        static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
        shard = read_runtime_sharded_initial_shard(args.sharded_restart_dir, context, rank=rank)
        state = runtime_sharded_initial_shard_to_jax_state(shard, context)
        setup_s = perf_counter() - setup_t0

        solve_t0 = perf_counter()
        solver_state = make_solver_state(
            field_solver=str(args.field_solver),
            ohms_law_backend=str(args.field_solver),
            iterative_tol=float(args.iterative_tol),
            iterative_atol=float(args.iterative_atol),
            iterative_maxiter=int(args.iterative_maxiter),
            gmg_preconditioner_precision=str(args.gmg_preconditioner_precision),
        )
        solved, diagnostics = solve_fields_for_state(state, static, solver_state)
        _block((solved.phi, solved.apar, solved.bpar, diagnostics))
        solve_s = perf_counter() - solve_t0

        local_report = runtime_sharded_initial_report(shard)
        field_report = _field_report(solved, diagnostics)
        reference_report = None
        allclose = bool(local_report["finite"] and field_report["finite"])
        if args.reference_restart is not None:
            reference_report = _compare_reference(
                args.reference_restart,
                shard,
                solved,
                atol=float(args.atol),
                rtol=float(args.rtol),
            )
            allclose = allclose and bool(reference_report["allclose"])

        report = {
            "schema": "genejax.phi_shard_field_solve_preflight.v1",
            "params": str(params_path),
            "mesh": str(mesh_path),
            "equilibrium": str(equilibrium_path),
            "sharded_restart_dir": str(args.sharded_restart_dir),
            "rank": rank,
            "device_backend_hint": device_backend_hint,
            "process": process_summary(),
            "distributed": None if distributed_config is None else {
                "coordinator_address": distributed_config.coordinator_address,
                "coordinator_bind_address": distributed_config.coordinator_bind_address,
                "num_processes": distributed_config.num_processes,
                "process_id": distributed_config.process_id,
                "local_device_ids": (
                    None if distributed_config.local_device_ids is None else list(distributed_config.local_device_ids)
                ),
            },
            "setup_s": setup_s,
            "field_solve_s": solve_s,
            "local_shard": local_report,
            "fields": field_report,
            "reference": reference_report,
            "allclose": allclose,
        }
        print(f"[phi-field] local shard: {local_report}", flush=True)
        print(f"[phi-field] fields: {field_report}", flush=True)
        if reference_report is not None:
            print(f"[phi-field] reference: {reference_report}", flush=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"[phi-field] wrote: {args.output}", flush=True)
        return 0 if allclose else 1
    finally:
        if distributed_initialized:
            shutdown_jax_distributed(barrier_name="phi_shard_field_solve_preflight_done")


def _field_report(state, diagnostics) -> dict[str, Any]:
    phi = np.asarray(state.phi)
    apar = np.asarray(state.apar)
    bpar = np.asarray(state.bpar)
    return {
        "phi_shape": list(phi.shape),
        "apar_shape": list(apar.shape),
        "bpar_shape": list(bpar.shape),
        "finite": bool(np.all(np.isfinite(phi)) and np.all(np.isfinite(apar)) and np.all(np.isfinite(bpar))),
        "phi_max_abs": float(np.max(np.abs(phi))) if phi.size else 0.0,
        "apar_max_abs": float(np.max(np.abs(apar))) if apar.size else 0.0,
        "bpar_max_abs": float(np.max(np.abs(bpar))) if bpar.size else 0.0,
        "max_residual_norm": _array_to_list(diagnostics.max_residual_norm),
        "max_relative_residual": _array_to_list(diagnostics.max_relative_residual),
        "iterations": _array_to_list(diagnostics.iterations),
    }


def _compare_reference(path: Path, shard, solved, *, atol: float, rtol: float) -> dict[str, Any]:
    reference = read_restart_h5(path)
    phi_slice = shard.phi_slice
    distribution = np.stack(
        [
            np.asarray(item.distribution[phi_slice], dtype=np.float64)
            for item in reference.species
        ],
        axis=1,
    )
    distribution_stats = _compare_arrays(shard.f, distribution, atol=atol, rtol=rtol)
    phi_stats = _compare_arrays(solved.phi, reference.fields.phi[phi_slice], atol=atol, rtol=rtol)
    apar_stats = _compare_arrays(solved.apar, reference.fields.apar[phi_slice], atol=atol, rtol=rtol)
    bpar_stats = _compare_arrays(solved.bpar, reference.fields.bpar[phi_slice], atol=atol, rtol=rtol)
    return {
        "path": str(path),
        "distribution": distribution_stats,
        "phi": phi_stats,
        "apar": apar_stats,
        "bpar": bpar_stats,
        "allclose": bool(
            distribution_stats["allclose"]
            and phi_stats["allclose"]
            and apar_stats["allclose"]
            and bpar_stats["allclose"]
        ),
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


def _array_to_list(value) -> Any:
    array = np.asarray(value)
    if array.ndim == 0:
        return array.item()
    return array.tolist()


def _block(value) -> None:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
    elif isinstance(value, (tuple, list)):
        for item in value:
            _block(item)
    elif hasattr(value, "_asdict"):
        for item in value:
            _block(item)


def _resolve_rank(explicit: int | None) -> int:
    if explicit is not None:
        return int(explicit)
    for key in ("GENEJAX_JAX_PROCESS_ID", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK"):
        value = os.environ.get(key)
        if value is not None:
            return int(value)
    try:
        import jax

        return int(jax.process_index())
    except Exception:
        return 0


def _configure_jax_platform_env(run) -> str:
    if not bool(run.gpu_offload.use_gpu_offload):
        return "cpu-or-default"
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
    return "cuda"


if __name__ == "__main__":
    raise SystemExit(main())
