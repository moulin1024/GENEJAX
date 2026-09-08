"""Worker process for explicit local JAX distributed workflow gates."""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import numpy as np

from genejax.workflows import RunRequest, run_case
from test_run_workflow import _slice_distribution_axis


def main() -> int:
    process_id = int(sys.argv[1])
    coordinator = sys.argv[2]
    case_dir = Path(sys.argv[3])
    out_dir = Path(sys.argv[4])
    axis = sys.argv[5]
    bind_address = "0.0.0.0:" + coordinator.rsplit(":", 1)[1]

    jax.distributed.initialize(
        coordinator_address=coordinator,
        coordinator_bind_address=bind_address,
        num_processes=2,
        process_id=process_id,
    )

    params = case_dir / "params_in.txt"
    single = run_case(
        RunRequest.from_paths(
            params,
            output_dir=out_dir / f"single_p{process_id}",
            field_solver="direct",
        )
    )
    distributed = run_case(
        RunRequest.from_paths(
            params,
            output_dir=out_dir / "distributed",
            field_solver="direct",
            field_solve_distribution="source_reduce",
            sharding=axis,
            distributed_backend="jax",
            jax_mode="distributed",
        )
    )

    report = dict(distributed.report.metadata)
    assert jax.process_count() == 2, jax.process_count()
    assert jax.process_index() == process_id, (jax.process_index(), process_id)
    assert report["jax_process_count"] == 2, report
    assert report["jax_process_index"] == process_id, report
    assert report["runtime_storage"] == "process_local", report
    assert report["distribution_storage"] == "process_local", report
    assert report["output_distribution"] == "sharded", report
    assert report["global_distribution_gather_count"] == 0, report
    start, end = report["process_local_slice"]
    np.testing.assert_allclose(
        distributed.run_result.state.distribution,
        _slice_distribution_axis(single.run_result.state.distribution, axis, start, end),
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    assert distributed.run_result.step_results == ()

    summary = out_dir / "distributed" / "genejax_run_summary.json"
    shard = out_dir / "distributed" / f"rank_{process_id:05d}" / "part_1" / "checkpoint_1.nc"
    rank_manifest = out_dir / "distributed" / f"rank_{process_id:05d}" / "manifest.json"
    assert shard.exists(), shard
    assert rank_manifest.exists(), rank_manifest
    if process_id == 0:
        assert summary.exists(), summary
    else:
        # Both ranks see the shared filesystem; visibility does not imply ownership.
        assert not any(item["kind"] in ("summary", "events") for item in distributed.output_manifest)
    print(f"axis={axis} process={process_id} local_slice={start}:{end} primary={process_id == 0}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
