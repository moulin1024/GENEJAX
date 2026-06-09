#!/usr/bin/env python
"""Smoke-test static RHS on phi-sharded JAX global arrays."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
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
    device_put_phi_sharded_state,
    initialize_jax_distributed_from_environment,
    make_phi_mesh,
    phi_runtime_shardings,
    process_summary,
    shutdown_jax_distributed,
    validate_phi_sharding_ready,
)
from genejax.workflows.run_cli import (  # noqa: E402
    _initial_context_and_state,
    _resolve_equilibrium_path,
    _resolve_mesh_path,
    _resolve_params_path,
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
        "--initial-perturbation",
        choices=("params", "none", "deterministic_noise"),
        default="params",
    )
    parser.add_argument("--spline-backend", choices=("scipy", "parallax-numpy"), default="parallax-numpy")
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument("--field-solver", choices=("multigrid",), default="multigrid")
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    parser.add_argument("--iterative-atol", type=float, default=1.0e-12)
    parser.add_argument("--iterative-maxiter", type=int, default=15)
    parser.add_argument("--gmg-preconditioner-precision", choices=("fp64", "fp32"), default="fp32")
    parser.add_argument(
        "--phi-partitions",
        type=int,
        default=None,
        help="Number of devices in the phi mesh. Defaults to all global JAX devices.",
    )
    parser.add_argument("--coordinator-port", type=int, default=None)
    parser.add_argument(
        "--skip-distributed",
        action="store_true",
        help="Do not call jax.distributed.initialize; useful for one-process local smoke tests.",
    )
    parser.add_argument("--skip-reference", action="store_true", help="Skip local full-RHS reference comparisons.")
    parser.add_argument("--atol", type=float, default=1.0e-10)
    parser.add_argument("--rtol", type=float, default=1.0e-10)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    parser.add_argument("--print-shards", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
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
        from genejax.jax.operators import static_rhs, static_rhs_phi_sharded_spmd
        from genejax.workflows.jax_runtime import build_jax_static_context, to_jax_state

        print("[phi-dist] starting phi-sharded static RHS smoke", flush=True)
        print(f"[phi-dist] params: {params_path}", flush=True)
        print(f"[phi-dist] mesh: {mesh_path}", flush=True)
        print(f"[phi-dist] equilibrium: {equilibrium_path}", flush=True)
        print(f"[phi-dist] device backend hint: {device_backend_hint}", flush=True)
        print(f"[phi-dist] jax backend: {jax.default_backend()}", flush=True)

        setup_t0 = perf_counter()
        context, host_state = _initial_context_and_state(
            args,
            params_path=params_path,
            mesh_path=mesh_path,
            equilibrium_path=equilibrium_path,
        )
        static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
        state = to_jax_state(host_state, context)

        phi_partitions = int(args.phi_partitions or len(jax.devices()))
        validate_phi_sharding_ready(state, phi_partitions=phi_partitions)
        phi_mesh = make_phi_mesh(phi_partitions=phi_partitions)
        sharded_state = device_put_phi_sharded_state(state, phi_mesh)
        shardings = phi_runtime_shardings(phi_mesh)
        shards = addressable_phi_shards(sharded_state.f)
        setup_s = perf_counter() - setup_t0

        print(f"[phi-dist] process: {process_summary()}", flush=True)
        if distributed_config is not None:
            print(f"[phi-dist] distributed: {asdict(distributed_config)}", flush=True)
        print(f"[phi-dist] phi_partitions: {phi_partitions}", flush=True)
        print(f"[phi-dist] f sharding: {sharded_state.f.sharding}", flush=True)
        print(f"[phi-dist] field sharding: {shardings['field']}", flush=True)
        print(f"[phi-dist] addressable phi shards: {len(shards)}", flush=True)

        reference_rhs = None
        reference_s = None
        if not args.skip_reference:
            ref_t0 = perf_counter()
            reference_rhs = static_rhs(state.f, state.phi, state.apar, state.bpar, static)
            reference_rhs.block_until_ready()
            reference_s = perf_counter() - ref_t0
            print(f"[phi-dist] full reference RHS elapsed: {reference_s:.6f}s", flush=True)

        shard_reports = []
        all_ok = True
        run_t0 = perf_counter()
        rhs_global = static_rhs_phi_sharded_spmd(
            sharded_state.f,
            sharded_state.phi,
            sharded_state.apar,
            sharded_state.bpar,
            static,
            phi_mesh,
        )
        rhs_global.block_until_ready()
        print(f"[phi-dist] global RHS sharding: {rhs_global.sharding}", flush=True)
        for shard in shards:
            rhs_local = rhs_global[shard.start : shard.stop]
            rhs_local.block_until_ready()
            report: dict[str, Any] = {
                **asdict(shard),
                "rhs_shape": list(rhs_local.shape),
                "rhs_sharding": str(getattr(rhs_local, "sharding", "n/a")),
            }
            if reference_rhs is not None:
                max_abs, max_rel, allclose = _compare_arrays(
                    rhs_local,
                    reference_rhs[shard.start : shard.stop],
                    atol=float(args.atol),
                    rtol=float(args.rtol),
                )
                report.update({"max_abs": max_abs, "max_rel": max_rel, "allclose": allclose})
                all_ok = all_ok and allclose
            shard_reports.append(report)
            if args.print_shards:
                print(f"[phi-dist]   shard report: {report}", flush=True)
        run_s = perf_counter() - run_t0

        output = {
            "schema": "genejax.phi_shard_distributed_static_rhs_smoke.v1",
            "params": str(params_path),
            "mesh": str(mesh_path),
            "equilibrium": str(equilibrium_path),
            "device_backend_hint": device_backend_hint,
            "process": process_summary(),
            "distributed": None if distributed_config is None else asdict(distributed_config),
            "phi_partitions": phi_partitions,
            "setup_s": setup_s,
            "reference_s": reference_s,
            "run_s": run_s,
            "rhs_global_sharding": str(rhs_global.sharding),
            "atol": float(args.atol),
            "rtol": float(args.rtol),
            "allclose": all_ok,
            "shards": shard_reports,
        }
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"[phi-dist] wrote: {args.output}", flush=True)
        return 0 if all_ok else 1
    finally:
        if distributed_initialized:
            shutdown_jax_distributed(barrier_name="phi_shard_static_rhs_smoke_done")


def _configure_jax_platform_env(run) -> str:
    if not bool(run.gpu_offload.use_gpu_offload):
        return "cpu-or-default"
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("TF_GPU_ALLOCATOR", "cuda_malloc_async")
    return "cuda"


def _compare_arrays(actual, expected, *, atol: float, rtol: float) -> tuple[float, float, bool]:
    actual_np = np.asarray(actual)
    expected_np = np.asarray(expected)
    diff = np.abs(actual_np - expected_np)
    denom = np.maximum(np.abs(expected_np), np.asarray(atol, dtype=expected_np.dtype))
    max_abs = float(np.max(diff)) if diff.size else 0.0
    max_rel = float(np.max(diff / denom)) if diff.size else 0.0
    allclose = bool(np.allclose(actual_np, expected_np, atol=atol, rtol=rtol))
    return max_abs, max_rel, allclose


if __name__ == "__main__":
    raise SystemExit(main())
