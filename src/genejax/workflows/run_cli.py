"""Run GeneJAX time stepping and write GENEX-style outputs."""

from __future__ import annotations

import argparse
from pathlib import Path

from genejax.workflows.run.materialize import (
    index_bounds as _index_bounds,
    materialize_runtime_state_for_output as _materialize_runtime_state_for_output,
    runtime_output_array as _runtime_output_array,
    shard_index_report as _shard_index_report,
)
from genejax.workflows.run.options import (
    configure_jax_backend_from_gpu_offload as _configure_jax_backend_from_gpu_offload,
    field_solve_distribution as _field_solve_distribution,
    gmg_preconditioner_precision as _gmg_preconditioner_precision,
    iterative_atol as _iterative_atol,
    resolve_runtime_sharding_from_params as _resolve_runtime_sharding_from_params,
    rk4_substeps as _rk4_substeps,
    spline_backend as _spline_backend,
)
from genejax.workflows.run.output import (
    append_diagnostics as _append_diagnostics,
    append_em_fields as _append_em_fields,
    append_time_only as _append_time_only,
    checkpoint_path_for_step as _checkpoint_path_for_step,
    part_dir_for_step as _part_dir_for_step,
    preflight_output_dir as _preflight_output_dir,
    prepare_output_dir as _prepare_output_dir,
    write_checkpoint as _write_checkpoint,
)
from genejax.workflows.run.paths import (
    mesh_arg as _mesh_arg,
    resolve_equilibrium_path as _resolve_equilibrium_path,
    resolve_mesh_path as _resolve_mesh_path,
    resolve_output_dir as _resolve_output_dir,
    resolve_params_path as _resolve_params_path,
)
from genejax.workflows.run.reporting import (
    aggregate_run_all_finite as _aggregate_run_all_finite,
    block_jax as _block_jax,
    jax_state_finite as _jax_state_finite,
    run_primary_print as _run_primary_print,
    sync_global_run as _sync_global_run,
)
from genejax.workflows.run.runtime import (
    RunRequest,
    _run_runtime_sharded,
    run_runtime_sharded,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "namelist",
        nargs="?",
        type=Path,
        help="GENEX-style namelist, usually params_in.txt in the case directory.",
    )
    parser.add_argument(
        "--sharded-restart-dir",
        type=Path,
        default=None,
        help=(
            "Precomputed sharded restart directory for checkpoint/audit starts. Required only when "
            "params_time_loop.start_from_checkpoint=.true.; analytic starts initialize in memory."
        ),
    )
    parser.add_argument(
        "--jax-distributed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Initialize JAX distributed for sharded runs from Slurm/GeneJAX environment variables.",
    )
    parser.add_argument("--coordinator-port", type=int, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to genejax_run next to the namelist. Pass . to write part_* in the case directory.",
    )
    parser.add_argument(
        "--field-solver",
        choices=("direct", "multigrid"),
        default="multigrid",
    )
    parser.add_argument("--iterative-tol", type=float, default=1.0e-10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return run_runtime_sharded(RunRequest.from_args(args))


if __name__ == "__main__":
    raise SystemExit(main())
