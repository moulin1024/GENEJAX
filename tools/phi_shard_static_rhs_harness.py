#!/usr/bin/env python
"""Check static RHS correctness under single-process phi shard simulation."""

from __future__ import annotations

import argparse
import json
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
from genejax.jax.distributed import make_runtime_mesh  # noqa: E402
from genejax.jax.integrator import (  # noqa: E402
    make_solver_state,
    solve_fields_for_state_sharded_spmd,
)
from genejax.jax.operators import (  # noqa: E402
    static_rhs,
    static_rhs_phi_shard,
    static_rhs_phi_sharded_simulated,
)
from genejax.jax.phi_sharding import partition_phi  # noqa: E402
from genejax.jax.sharding import RuntimeShardingConfig, make_runtime_layout  # noqa: E402
from genejax.workflows.context import build_static_context_from_ref  # noqa: E402
from genejax.workflows.jax_runtime import (  # noqa: E402
    build_jax_static_context,
    make_sharded_initial_jax_state_from_context,
)
from genejax.workflows.run.options import (  # noqa: E402
    configure_jax_backend_from_gpu_offload as _configure_jax_backend_from_gpu_offload,
    field_solve_distribution as _field_solve_distribution,
    gmg_preconditioner_precision as _gmg_preconditioner_precision,
    iterative_atol as _iterative_atol,
    rk4_substeps as _rk4_substeps,
    spline_backend as _spline_backend,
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
        "--shards",
        default="2,4",
        help="Comma-separated phi shard counts to simulate.",
    )
    parser.add_argument("--atol", type=float, default=1.0e-10)
    parser.add_argument("--rtol", type=float, default=1.0e-10)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    parser.add_argument(
        "--print-shards",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print per-shard ranges and errors.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    params_path = _resolve_params_path(args)
    mesh_path = _resolve_mesh_path(args, params_path)
    equilibrium_path = _resolve_equilibrium_path(args, params_path)
    run = read_run_config(params_path)
    device_backend = _configure_jax_backend_from_gpu_offload(run)

    print("[phi-shard] starting static RHS correctness harness", flush=True)
    print(f"[phi-shard] params: {params_path}", flush=True)
    print(f"[phi-shard] mesh: {mesh_path}", flush=True)
    print(f"[phi-shard] equilibrium: {equilibrium_path}", flush=True)
    print(f"[phi-shard] device backend: {device_backend}", flush=True)

    setup_t0 = perf_counter()
    context = build_static_context_from_ref(
        params_path=params_path,
        mesh_path=mesh_path,
        equilibrium_path=equilibrium_path,
        spline_backend=_spline_backend(args),
        rk4_substeps=_rk4_substeps(args),
    )
    static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
    sharding_config = RuntimeShardingConfig()
    runtime_mesh = make_runtime_mesh(sharding_config)
    runtime_layout = make_runtime_layout(sharding_config, runtime_mesh)
    state = make_sharded_initial_jax_state_from_context(context, runtime_mesh, sharding_config)
    solver = make_solver_state(
        field_solver=str(args.field_solver),
        ohms_law_backend=str(args.field_solver),
        iterative_tol=float(args.iterative_tol),
        iterative_atol=_iterative_atol(context.run, float(args.iterative_tol)),
        iterative_maxiter=int(context.run.field_solve.maxiter),
        gmg_preconditioner_precision=_gmg_preconditioner_precision(args),
        field_solve_distribution=_field_solve_distribution(args),
    )
    state, field_solve_diagnostics = solve_fields_for_state_sharded_spmd(state, static, solver, runtime_layout)
    state.f.block_until_ready()
    setup_s = perf_counter() - setup_t0

    import jax

    n_phi = int(state.f.shape[0])
    shard_counts = _parse_shard_counts(args.shards)
    print(f"[phi-shard] n_phi: {n_phi}", flush=True)
    print(f"[phi-shard] shard counts: {shard_counts}", flush=True)

    full_t0 = perf_counter()
    full_rhs = static_rhs(state.f, state.phi, state.apar, state.bpar, static)
    full_rhs.block_until_ready()
    full_s = perf_counter() - full_t0
    print(f"[phi-shard] full RHS elapsed: {full_s:.6f}s", flush=True)

    reports = []
    all_ok = True
    for shard_count in shard_counts:
        report = _check_shard_count(
            state,
            static,
            full_rhs,
            shard_count=shard_count,
            atol=float(args.atol),
            rtol=float(args.rtol),
            print_shards=bool(args.print_shards),
        )
        reports.append(report)
        all_ok = all_ok and bool(report["allclose"])
        status = "ok" if report["allclose"] else "FAIL"
        print(
            f"[phi-shard] shards={shard_count}: {status} "
            f"max_abs={report['max_abs']:.6e} max_rel={report['max_rel']:.6e} "
            f"elapsed={report['elapsed_s']:.6f}s",
            flush=True,
        )

    output = {
        "schema": "genejax.phi_shard_static_rhs_harness.v1",
        "params": str(params_path),
        "mesh": str(mesh_path),
        "equilibrium": str(equilibrium_path),
        "device_backend": str(device_backend),
        "n_phi": n_phi,
        "setup_s": setup_s,
        "initial_field_iterations": int(np.asarray(field_solve_diagnostics.iterations).max()),
        "full_rhs_s": full_s,
        "atol": float(args.atol),
        "rtol": float(args.rtol),
        "results": reports,
        "allclose": all_ok,
        "jax": {
            "process_index": int(jax.process_index()),
            "process_count": int(jax.process_count()),
            "devices": [str(device) for device in jax.devices()],
        },
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[phi-shard] wrote: {args.output}", flush=True)
    return 0 if all_ok else 1


def _check_shard_count(
    state,
    static,
    full_rhs,
    *,
    shard_count: int,
    atol: float,
    rtol: float,
    print_shards: bool,
) -> dict[str, Any]:
    n_phi = int(state.f.shape[0])
    ranges = partition_phi(n_phi, shard_count)
    shard_reports = []
    start_time = perf_counter()
    for item in ranges:
        center = static_rhs_phi_shard(
            state.f,
            state.phi,
            state.apar,
            state.bpar,
            static,
            item,
        )
        center.block_until_ready()
        ref = full_rhs[item.start : item.stop]
        max_abs, max_rel, allclose = _compare_arrays(center, ref, atol=atol, rtol=rtol)
        shard_report = {
            **asdict(item),
            "max_abs": max_abs,
            "max_rel": max_rel,
            "allclose": allclose,
        }
        shard_reports.append(shard_report)
        if print_shards:
            print(
                f"[phi-shard]   shard={item.shard_index} range=[{item.start},{item.stop}) "
                f"window={item.window_indices} max_abs={max_abs:.6e} "
                f"max_rel={max_rel:.6e} allclose={allclose}",
                flush=True,
            )
    sharded_rhs = static_rhs_phi_sharded_simulated(
        state.f,
        state.phi,
        state.apar,
        state.bpar,
        static,
        shard_count=shard_count,
    )
    sharded_rhs.block_until_ready()
    elapsed_s = perf_counter() - start_time
    max_abs, max_rel, allclose = _compare_arrays(sharded_rhs, full_rhs, atol=atol, rtol=rtol)
    return {
        "shard_count": shard_count,
        "elapsed_s": elapsed_s,
        "max_abs": max_abs,
        "max_rel": max_rel,
        "allclose": allclose,
        "shards": shard_reports,
    }


def _compare_arrays(actual, expected, *, atol: float, rtol: float) -> tuple[float, float, bool]:
    actual_np = np.asarray(actual)
    expected_np = np.asarray(expected)
    diff = np.abs(actual_np - expected_np)
    denom = np.maximum(np.abs(expected_np), np.asarray(atol, dtype=expected_np.dtype))
    max_abs = float(np.max(diff)) if diff.size else 0.0
    max_rel = float(np.max(diff / denom)) if diff.size else 0.0
    allclose = bool(np.allclose(actual_np, expected_np, atol=atol, rtol=rtol))
    return max_abs, max_rel, allclose


def _parse_shard_counts(raw: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in raw.replace(";", ",").split(",") if item.strip())
    if not values:
        raise ValueError("--shards must contain at least one positive integer")
    if any(value <= 0 for value in values):
        raise ValueError(f"--shards must be positive; got {values!r}")
    return values


if __name__ == "__main__":
    raise SystemExit(main())
