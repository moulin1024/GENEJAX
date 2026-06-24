"""Run refactor time stepping from a case namelist."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from genejax_refactor.io import serialize_runtime_report
from genejax_refactor.workflows import RunRequest, run_case


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("namelist", type=Path)
    parser.add_argument("--mesh", type=Path, default=None)
    parser.add_argument("--equilibrium", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--field-solver", choices=("direct", "gmg", "multigrid"), default="gmg")
    parser.add_argument("--time-scheme", choices=("rk4", "rk4-3/8", "ab4"), default="rk4")
    parser.add_argument("--iterative-tol", type=float, default=1.0e-8)
    parser.add_argument("--iterative-atol", type=float, default=None)
    parser.add_argument("--iterative-maxiter", type=int, default=None)
    parser.add_argument("--gmg-preconditioner-precision", choices=("fp32", "fp64"), default="fp32")
    parser.add_argument(
        "--field-recycle-rank",
        type=int,
        default=None,
        help="Set the same recycle rank for quasineutrality and Ampere; experimental.",
    )
    parser.add_argument("--quasineutrality-recycle-rank", type=int, default=0)
    parser.add_argument("--ampere-recycle-rank", type=int, default=0)
    parser.add_argument("--ohm-recycle-rank", type=int, default=0)
    parser.add_argument(
        "--field-solve-distribution",
        choices=("owner_broadcast", "equation_split", "source_reduce", "distributed_solver"),
        default="owner_broadcast",
    )
    parser.add_argument(
        "--sharding",
        choices=("single", "single_process", "phi", "vp", "v_parallel", "mu", "sp", "species"),
        default="single",
    )
    parser.add_argument("--distributed-backend", choices=("local", "jax"), default="local")
    parser.add_argument("--jax-mode", choices=("single_host", "distributed"), default="single_host")
    parser.add_argument("--jax-axis", choices=("phi", "vp", "v_parallel", "mu", "sp", "species"), default=None)
    parser.add_argument("--jax-process-count", default="auto")
    parser.add_argument("--jax-coordinator-address", default=None)
    parser.add_argument("--output-distribution", choices=("auto", "sharded", "global"), default="auto")
    parser.add_argument("--restart-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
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
        field_recycle_rank=args.field_recycle_rank,
        quasineutrality_recycle_rank=args.quasineutrality_recycle_rank,
        ampere_recycle_rank=args.ampere_recycle_rank,
        ohm_recycle_rank=args.ohm_recycle_rank,
        field_solve_distribution=args.field_solve_distribution,
        sharding=args.jax_axis if args.jax_axis is not None else args.sharding,
        distributed_backend=args.distributed_backend,
        jax_mode=args.jax_mode,
        jax_process_count=args.jax_process_count,
        jax_coordinator_address=args.jax_coordinator_address,
        output_distribution=args.output_distribution,
        restart_dir=args.restart_dir,
        time_scheme=args.time_scheme,
    )
    artifacts = run_case(request)
    print(json.dumps(serialize_runtime_report(artifacts.report), indent=2), flush=True)
    return 0 if bool(dict(artifacts.report.metadata).get("all_finite", False)) else 1


if __name__ == "__main__":
    raise SystemExit(main())
