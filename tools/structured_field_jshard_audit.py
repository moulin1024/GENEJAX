#!/usr/bin/env python
"""Audit structured field GMG with one-dimensional j-axis sharding."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from genejax.jax.field_assembly import (  # noqa: E402
    compressed_fields_to_structured_tiles,
    field_operator_hierarchy_to_structured_tiles,
    field_operator_to_structured_tiles,
)
from genejax.jax.operators import (  # noqa: E402
    collision_moments,
    coulomb_logarithm,
    field_inputs,
)
from genejax.jax.stage import (  # noqa: E402
    compute_ohm_buffers,
    compute_pre_dynamic_rhs,
    field_operator_hierarchies_for_stage,
    ohm_operator_hierarchy_for_stage,
)
from genejax.numerics.gmg_linear_solves import (  # noqa: E402
    StructuredFieldJShardingConfig,
    solve_field_operator_gmg_structured_jsharded_batched,
    solve_field_operator_gmg_structured_tile_batched,
    structured_field_jsharded_matvec_batched,
    structured_field_jsharded_vcycle_batched,
    validate_structured_j_sharding,
)
from genejax.numerics.gmg_linear_solves.structured_jax import (  # noqa: E402
    _dense_gmg_vcycle_preconditioner,
    _dense_level_matvec,
)
from genejax.workflows.context import build_static_context_from_ref  # noqa: E402
from genejax.workflows.jax_runtime import (  # noqa: E402
    build_jax_static_context,
    initialize_jax_state,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("data/audit_ref/default/params_in.txt"))
    parser.add_argument("--mesh", type=Path, default=Path("data/audit_ref/generated/mesh_jax.nc"))
    parser.add_argument("--equilibrium", type=Path, default=Path("data/audit_ref/default/TCV-X21.nc"))
    parser.add_argument("--equation", choices=("quasineutrality", "ampere", "ohm"), default="quasineutrality")
    parser.add_argument("--phi-index", type=int, default=0)
    parser.add_argument("--n-levels", type=int, default=3)
    parser.add_argument("--j-shards", type=int, default=1)
    parser.add_argument("--use-shard-map", choices=("auto", "true", "false"), default="auto")
    parser.add_argument("--jax-distributed", action="store_true")
    parser.add_argument("--coordinator-port", type=int, default=None)
    parser.add_argument("--maxiter", type=int, default=15)
    parser.add_argument("--solver-tol", type=float, default=1.0e-10)
    parser.add_argument("--solver-atol", type=float, default=1.0e-12)
    parser.add_argument("--preconditioner-precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument("--gmg-presweeps", type=int, default=None)
    parser.add_argument("--gmg-postsweeps", type=int, default=None)
    parser.add_argument("--gmg-coarsest-sweeps", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--atol-solution", type=float, default=1.0e-8)
    parser.add_argument("--atol-residual", type=float, default=1.0e-8)
    parser.add_argument("--output", type=Path, default=Path("data/audit_ref/reports/structured_field_jshard_audit.json"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    distributed: dict[str, Any] | None = None
    if args.jax_distributed:
        if args.use_shard_map == "false":
            raise ValueError("--jax-distributed requires --use-shard-map auto or true")
        distributed = _initialize_jax_distributed(args.coordinator_port)
        print(
            "[jshard-audit] jax distributed: "
            f"process_id={distributed['process_id']} "
            f"num_processes={distributed['num_processes']} "
            f"coordinator={distributed['coordinator_address']} "
            f"local_device_ids={distributed['local_device_ids']}",
            flush=True,
        )
    process_index = int(jax.process_index())
    is_primary = process_index == 0
    if args.jax_distributed and int(args.j_shards) != int(jax.device_count()):
        raise ValueError(
            f"--jax-distributed currently requires --j-shards ({int(args.j_shards)}) "
            f"to equal global JAX device_count ({int(jax.device_count())})"
        )
    if int(args.n_levels) < 2:
        raise ValueError("--n-levels must be >= 2 for j-sharded GMG")
    host_context = build_static_context_from_ref(
        params_path=args.params,
        mesh_path=args.mesh,
        equilibrium_path=args.equilibrium,
    )
    host_context = replace(
        host_context,
        run=replace(host_context.run, mesh=replace(host_context.run.mesh, n_levels=int(args.n_levels))),
    )
    static = build_jax_static_context(host_context, n_phi=int(host_context.run.mesh.n_points_phi))
    state = initialize_jax_state(host_context, static)
    inputs = field_inputs(state.f, static)
    phi_index = int(args.phi_index)
    if not (0 <= phi_index < int(static.n_phi)):
        raise ValueError(f"--phi-index must be in [0, {int(static.n_phi)})")

    coeffs, rhs, diag, levels = _equation_system(args.equation, inputs, state, static, phi_index)
    tile_coeffs, tile_diag = field_operator_to_structured_tiles(coeffs, diag, static)
    tile_rhs = compressed_fields_to_structured_tiles(rhs[None, :], static)[0]
    tile_levels = field_operator_hierarchy_to_structured_tiles(levels, static)
    batched_levels = _batch_levels(tile_levels, static)
    batched_coeffs = tile_coeffs[None, ...]
    batched_rhs = tile_rhs[None, ...]
    batched_diag = tile_diag[None, ...]
    use_shard_map = _use_shard_map_value(args.use_shard_map)
    config = StructuredFieldJShardingConfig(
        int(args.j_shards),
        use_shard_map=use_shard_map,
    )
    validate_structured_j_sharding(static, config)

    solve_kwargs = dict(
        level_operators=batched_levels,
        x0=jnp.zeros_like(batched_rhs),
        tol=float(args.solver_tol),
        atol=float(args.solver_atol),
        maxiter=int(args.maxiter),
        preconditioner_precision=str(args.preconditioner_precision),
        gmg_presweeps=args.gmg_presweeps,
        gmg_postsweeps=args.gmg_postsweeps,
        gmg_coarsest_sweeps=args.gmg_coarsest_sweeps,
    )
    reference_solution, reference_diag, reference_timing = _time_callable(
        lambda: solve_field_operator_gmg_structured_tile_batched(
            batched_coeffs,
            batched_rhs,
            batched_diag,
            static,
            **solve_kwargs,
        ),
        warmup=int(args.warmup),
        repeats=int(args.repeats),
    )
    sharded_solution, sharded_diag, sharded_timing = _time_callable(
        lambda: solve_field_operator_gmg_structured_jsharded_batched(
            batched_coeffs,
            batched_rhs,
            batched_diag,
            static,
            config,
            **solve_kwargs,
        ),
        warmup=int(args.warmup),
        repeats=int(args.repeats),
    )
    _, _, reference_matvec_timing = _time_callable(
        lambda solution: _dense_level_matvec(batched_coeffs, solution, static.field_solver_arrays["gmg_hierarchy"][0]),
        reference_solution,
        warmup=int(args.warmup),
        repeats=int(args.repeats),
    )
    sharded_matvec, _, sharded_matvec_timing = _time_callable(
        lambda solution: structured_field_jsharded_matvec_batched(batched_coeffs, solution, static, config),
        sharded_solution,
        warmup=int(args.warmup),
        repeats=int(args.repeats),
    )
    _, _, reference_vcycle_timing = _time_callable(
        lambda: _dense_gmg_vcycle_preconditioner(
            batched_rhs,
            batched_diag,
            batched_levels,
            static,
            presweeps_override=args.gmg_presweeps,
            postsweeps_override=args.gmg_postsweeps,
            coarsest_sweeps_override=args.gmg_coarsest_sweeps,
        ),
        warmup=int(args.warmup),
        repeats=int(args.repeats),
    )
    _, _, sharded_vcycle_timing = _time_callable(
        lambda: structured_field_jsharded_vcycle_batched(
            batched_rhs,
            batched_diag,
            static,
            config,
            level_operators=batched_levels,
            preconditioner_precision=str(args.preconditioner_precision),
            gmg_presweeps=args.gmg_presweeps,
            gmg_postsweeps=args.gmg_postsweeps,
            gmg_coarsest_sweeps=args.gmg_coarsest_sweeps,
        ),
        warmup=int(args.warmup),
        repeats=int(args.repeats),
    )

    reference_residual = _dense_level_matvec(
        batched_coeffs,
        reference_solution,
        static.field_solver_arrays["gmg_hierarchy"][0],
    ) - batched_rhs
    sharded_residual = sharded_matvec - batched_rhs
    delta = sharded_solution - reference_solution
    reference_norm = jnp.linalg.norm(reference_solution)
    local_j = int(static.field_solver_arrays["gmg_hierarchy"][0]["structured"]["shape_j"]) // int(args.j_shards)
    report = {
        "schema": "genejax.structured_field_jshard_audit.v1",
        "equation": str(args.equation),
        "phi_index": phi_index,
        "n_levels": int(args.n_levels),
        "j_shards": int(args.j_shards),
        "use_shard_map": _actual_execution_mode(config),
        "n_points": int(static.field_solver_arrays["n_points"]),
        "tile_shape": [
            int(static.field_solver_arrays["gmg_hierarchy"][0]["structured"]["shape_i"]),
            int(static.field_solver_arrays["gmg_hierarchy"][0]["structured"]["shape_j"]),
        ],
        "local_tile_shape": [
            int(static.field_solver_arrays["gmg_hierarchy"][0]["structured"]["shape_i"]),
            local_j,
        ],
        "halo_amplification": float((local_j + 2) / max(local_j, 1)),
        "maxiter": int(args.maxiter),
        "solver_tol": float(args.solver_tol),
        "solver_atol": float(args.solver_atol),
        "preconditioner_precision": str(args.preconditioner_precision),
        "gmg_presweeps": args.gmg_presweeps,
        "gmg_postsweeps": args.gmg_postsweeps,
        "gmg_coarsest_sweeps": args.gmg_coarsest_sweeps,
        "jax_distributed": bool(args.jax_distributed),
        "process_count": int(jax.process_count()),
        "global_device_count": int(jax.device_count()),
        "local_device_count": int(jax.local_device_count()),
        "distributed": distributed,
        "reference_timing": reference_timing,
        "sharded_timing": sharded_timing,
        "reference_matvec_timing": reference_matvec_timing,
        "sharded_matvec_timing": sharded_matvec_timing,
        "reference_vcycle_timing": reference_vcycle_timing,
        "sharded_vcycle_timing": sharded_vcycle_timing,
        "reference_iterations": int(np.asarray(_diag_get(reference_diag, "iterations"))),
        "sharded_iterations": int(np.asarray(_diag_get(sharded_diag, "iterations"))),
        "reference_residual_norm": float(jnp.linalg.norm(reference_residual)),
        "sharded_residual_norm": float(jnp.linalg.norm(sharded_residual)),
        "solution_l2_delta": float(jnp.linalg.norm(delta)),
        "solution_relative_l2_delta": float(
            jnp.linalg.norm(delta) / jnp.maximum(reference_norm, jnp.asarray(1.0e-300, dtype=jnp.float64))
        ),
        "solution_linf_delta": float(jnp.max(jnp.abs(delta))),
    }
    report["timing_comparison"] = {
        "reference_mean_s": float(reference_timing["mean_s"]),
        "sharded_mean_s": float(sharded_timing["mean_s"]),
        "sharded_over_reference": float(sharded_timing["mean_s"] / reference_timing["mean_s"])
        if float(reference_timing["mean_s"]) > 0.0
        else None,
    }
    report["passed"] = bool(
        report["solution_linf_delta"] <= float(args.atol_solution)
        and report["sharded_residual_norm"] <= float(args.atol_residual)
    )
    report["tolerances"] = {
        "atol_solution": float(args.atol_solution),
        "atol_residual": float(args.atol_residual),
    }
    if is_primary:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(_json_value(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {args.output}", flush=True)
        print(json.dumps(_json_value(report), indent=2, sort_keys=True), flush=True)
    if distributed is not None:
        _shutdown_jax_distributed()
    return 0 if report["passed"] else 1


def _equation_system(equation: str, inputs, state, static, phi_index: int):
    if equation == "quasineutrality":
        (
            qn_coeffs,
            qn_rhs,
            qn_diag,
            qn_levels,
            *_,
        ) = field_operator_hierarchies_for_stage(inputs, static, phi_index)
        return qn_coeffs, qn_rhs, qn_diag, qn_levels
    if equation == "ampere":
        (
            *_,
            amp_coeffs,
            amp_rhs,
            amp_diag,
            amp_levels,
        ) = field_operator_hierarchies_for_stage(inputs, static, phi_index)
        return amp_coeffs, amp_rhs, amp_diag, amp_levels
    collog = coulomb_logarithm(collision_moments(state.f, static), static)
    pre_dynamic_df, _ = compute_pre_dynamic_rhs(state, static, collog)
    lambda_ohm, b_ohm, _ = compute_ohm_buffers(state, pre_dynamic_df, static)
    return ohm_operator_hierarchy_for_stage(lambda_ohm, b_ohm, static, phi_index)


def _time_callable(fn, *fn_args, warmup: int, repeats: int):
    import jax

    compiled = jax.jit(fn)
    last = compiled(*fn_args)
    _block_until_ready(last)
    for _ in range(max(0, int(warmup))):
        last = compiled(*fn_args)
        _block_until_ready(last)
    times = []
    for _ in range(max(1, int(repeats))):
        t0 = time.perf_counter()
        last = compiled(*fn_args)
        _block_until_ready(last)
        times.append(time.perf_counter() - t0)
    return (*_result_pair(last), _timing(times, warmup, repeats))


def _result_pair(value):
    if isinstance(value, tuple) and len(value) == 2:
        return value
    return value, None


def _timing(times: list[float], warmup: int, repeats: int) -> dict[str, Any]:
    return {
        "warmup": int(warmup),
        "repeats": int(repeats),
        "mean_s": float(np.mean(times)),
        "median_s": float(np.median(times)),
        "min_s": float(np.min(times)),
        "max_s": float(np.max(times)),
        "times_s": [float(item) for item in times],
    }


def _batch_levels(levels, static):
    hierarchy = static.field_solver_arrays["gmg_hierarchy"]
    return tuple(
        {
            "level": hierarchy[level_index],
            "coeffs": level["coeffs"][None, ...],
            "diag": level["diag"][None, ...],
        }
        for level_index, level in enumerate(levels)
    )


def _use_shard_map_value(value: str) -> bool | str:
    if value == "auto":
        return "auto"
    return value == "true"


def _actual_execution_mode(config: StructuredFieldJShardingConfig) -> str:
    import jax

    if config.use_shard_map == "auto":
        return "shard_map" if jax.device_count() >= int(config.n_procs_j) else "vmap-simulated"
    return "shard_map" if bool(config.use_shard_map) else "vmap-simulated"


def _diag_get(diagnostics, name: str):
    if isinstance(diagnostics, dict):
        return diagnostics[name]
    return getattr(diagnostics, name)


def _block_until_ready(value) -> None:
    import jax

    for leaf in jax.tree_util.tree_leaves(value):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _initialize_jax_distributed(port: int | None) -> dict[str, Any]:
    import jax

    config = _resolve_jax_distributed_config(port)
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

        multihost_utils.sync_global_devices("structured_field_jshard_audit_done")
    except Exception as exc:  # pragma: no cover - shutdown diagnostics only
        print(f"[jshard-audit] distributed shutdown sync failed: {exc!r}", flush=True)
    jax.distributed.shutdown()


def _resolve_jax_distributed_config(port: int | None) -> dict[str, Any]:
    selected_port = _resolve_coordinator_port(port)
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
        coordinator = f"{host}:{selected_port}"
    if bind is None:
        bind = coordinator
    return {
        "coordinator_address": coordinator,
        "coordinator_bind_address": bind,
        "num_processes": int(num_processes),
        "process_id": int(process_id),
        "local_device_ids": _resolve_local_device_ids(),
    }


def _resolve_coordinator_port(port: int | None) -> int:
    if port is not None:
        return int(port)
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


if __name__ == "__main__":
    raise SystemExit(main())
