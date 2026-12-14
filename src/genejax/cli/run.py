"""Run solver time stepping from a case namelist."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from genejax.backend.jax_process import initialize_jax_distributed
from genejax.io import serialize_runtime_report
from genejax.workflows import RunRequest, run_case


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("namelist", type=Path)
    parser.add_argument("--mesh", type=Path, default=None)
    parser.add_argument("--equilibrium", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--field-solver", choices=("direct", "gmg", "multigrid", "hypre"), default="gmg")
    parser.add_argument("--time-stepping-scheme", choices=("rk4", "ferk4", "fe-lsrk54"), default=None)
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    parser.add_argument("--iterative-atol", type=float, default=None)
    parser.add_argument("--iterative-maxiter", type=int, default=None)
    parser.add_argument("--gmg-preconditioner-precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument(
        "--field-solve-distribution",
        choices=("owner_broadcast", "equation_split", "source_reduce", "distributed_solver"),
        default="owner_broadcast",
    )
    parser.add_argument(
        "--sharding",
        choices=("single", "single_process", "phi", "vp", "v_parallel", "mu", "sp", "species", "phi_species"),
        default="single",
    )
    parser.add_argument("--distributed-backend", choices=("local", "jax"), default="local")
    parser.add_argument("--jax-mode", choices=("single_host", "distributed"), default="single_host")
    parser.add_argument("--jax-axis", choices=("phi", "vp", "v_parallel", "mu", "sp", "species"), default=None)
    parser.add_argument("--jax-process-count", default="auto")
    parser.add_argument("--phi-partitions", type=int, default=1)
    parser.add_argument("--species-partitions", type=int, default=1)
    parser.add_argument("--mu-partitions", type=int, default=1,
                        help="Mu partitions within bounded phi_species execution.")
    parser.add_argument("--vp-partitions", type=int, default=1,
                        help="Parallel-velocity partitions within bounded phi_species execution.")
    parser.add_argument("--rz-partitions", type=int, default=1,
                        help="Spatial RZ partitions with distributed GMG and unique field-plane owners.")
    parser.add_argument("--memory-mode", choices=("auto", "bounded", "minimum", "legacy"), default="auto",
                        help="minimum bounds local stencil scratch to two mu points and disables RHS caching.")
    parser.add_argument("--cache-endpoint-rhs", action="store_true",
                        help="Retain one full endpoint RHS in bounded FERK4; default recomputes it.")
    parser.add_argument("--jax-coordinator-address", default=None)
    parser.add_argument("--jax-process-id", type=int, default=None, help="Rank for explicit JAX startup; otherwise discover from the launcher.")
    parser.add_argument("--output-distribution", choices=("auto", "sharded", "global"), default="auto")
    parser.add_argument("--restart-dir", type=Path, default=None)
    parser.add_argument("--profile", action="store_true", help="Record synchronized timestep components (single-layout GMG).")
    parser.add_argument("--profile-warmup-steps", type=int, default=3, help="Initial steps excluded from profile averages (default: 3).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.jax_mode == "distributed" and args.distributed_backend == "jax":
        local_ids = os.environ.get("GENEJAX_JAX_LOCAL_DEVICE_IDS")
        initialize_jax_distributed(
            coordinator_address=args.jax_coordinator_address,
            num_processes=None if args.jax_process_count == "auto" else int(args.jax_process_count),
            process_id=args.jax_process_id,
            local_device_ids=None if local_ids is None else tuple(int(value) for value in local_ids.split(",")),
        )
    request = RunRequest.from_paths(
        args.namelist,
        mesh=args.mesh,
        equilibrium=args.equilibrium,
        output_dir=args.output_dir,
        field_solver=args.field_solver,
        iterative_tol=args.iterative_tol,
        iterative_atol=args.iterative_atol,
        iterative_maxiter=args.iterative_maxiter,
        gmg_preconditioner_precision=args.gmg_preconditioner_precision,
        field_solve_distribution=args.field_solve_distribution,
        sharding=args.jax_axis if args.jax_axis is not None else args.sharding,
        distributed_backend=args.distributed_backend,
        jax_mode=args.jax_mode,
        jax_process_count=args.jax_process_count,
        jax_coordinator_address=args.jax_coordinator_address,
        output_distribution=args.output_distribution,
        restart_dir=args.restart_dir,
        profile=args.profile,
        profile_warmup_steps=args.profile_warmup_steps,
        phi_partitions=args.phi_partitions,
        species_partitions=args.species_partitions,
        mu_partitions=args.mu_partitions,
        vp_partitions=args.vp_partitions,
        rz_partitions=args.rz_partitions,
        memory_mode=args.memory_mode,
        cache_endpoint_rhs=args.cache_endpoint_rhs,
        time_stepping_scheme=args.time_stepping_scheme,
    )
    artifacts = run_case(request)
    print(json.dumps(serialize_runtime_report(artifacts.report), indent=2), flush=True)
    return 0 if bool(dict(artifacts.report.metadata).get("all_finite", False)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
