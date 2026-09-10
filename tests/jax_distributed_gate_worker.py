"""Worker process for explicit local JAX distributed workflow gates."""

from __future__ import annotations

import sys
from dataclasses import replace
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
    solver = sys.argv[6] if len(sys.argv) > 6 else "direct"
    parts = int(sys.argv[7]) if len(sys.argv) > 7 else 2
    bind_address = "0.0.0.0:" + coordinator.rsplit(":", 1)[1]

    jax.distributed.initialize(
        coordinator_address=coordinator,
        coordinator_bind_address=bind_address,
        num_processes=parts,
        process_id=process_id,
    )

    if axis == "phi":
        from genejax.backend.jax_collectives import jax_process_halo_axis_array
        # Uneven and one-plane shards exercise forwarding across rank boundaries.
        for size in (parts, parts + 1, 9):
            full = np.arange(size * 3, dtype=np.float64).reshape(size, 3)
            shards = np.array_split(full, parts)
            start = sum(len(item) for item in shards[:process_id])
            halo = jax_process_halo_axis_array(
                shards[process_id], axis_index=0, process_index=process_id,
                process_count=parts, width=2, boundary="periodic",
            )
            np.testing.assert_array_equal(halo, full[np.arange(start - 2, start + len(shards[process_id]) + 2) % size])
            halo = jax_process_halo_axis_array(
                shards[process_id].T, axis_index=-1, process_index=process_id,
                process_count=parts, width=2, boundary="none",
            )
            padded = np.pad(full, ((2, 2), (0, 0)))
            np.testing.assert_array_equal(halo, padded[start:start + len(shards[process_id]) + 4].T)

    params = case_dir / "params_in.txt"
    single = run_case(
        RunRequest.from_paths(
            params,
            output_dir=out_dir / f"single_p{process_id}",
            field_solver=solver,
        )
    )
    if axis == "phi":
        from genejax.backend import jax_collectives
        original_gather = jax_collectives._process_allgather

        def scalar_only(array, *, tiled):
            assert array.ndim == 0, "phi runtime must not gather distribution, fields, or sources"
            return original_gather(array, tiled=tiled)

        jax_collectives._process_allgather = scalar_only

    distributed = run_case(
        RunRequest.from_paths(
            params,
            output_dir=out_dir / "distributed",
            field_solver=solver,
            field_solve_distribution="source_reduce",
            sharding=axis,
            distributed_backend="jax",
            jax_mode="distributed",
        )
    )

    report = dict(distributed.report.metadata)
    assert jax.process_count() == parts, jax.process_count()
    assert jax.process_index() == process_id, (jax.process_index(), process_id)
    assert report["jax_process_count"] == parts, report
    assert report["jax_process_index"] == process_id, report
    assert report["runtime_storage"] == "process_local", report
    assert report["distribution_storage"] == "process_local", report
    assert report["output_distribution"] == "sharded", report
    assert report["global_distribution_gather_count"] == 0, report
    assert report["all_finite"], report
    start, end = report["process_local_slice"]
    np.testing.assert_allclose(
        distributed.run_result.state.distribution,
        _slice_distribution_axis(single.run_result.state.distribution, axis, start, end),
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    if axis == "phi":
        for name in ("phi", "apar", "bpar", "epar"):
            np.testing.assert_allclose(
                getattr(distributed.run_result.state.fields, name),
                getattr(single.run_result.state.fields, name)[start:end],
                rtol=1.e-9, atol=1.e-11,
            )
    assert distributed.run_result.step_results == ()

    if axis == "phi":
        from netCDF4 import Dataset
        with Dataset(out_dir / f"single_p{process_id}" / "part_1" / "checkpoint_1.nc") as ds:
            initial = np.asarray(ds["dist_func"][0]).transpose(3, 0, 4, 2, 1)
        assert np.linalg.norm(np.asarray(single.run_result.state.distribution) - initial) > 1.e-10
        for mode in ("single", "distributed"):
            is_distributed = mode == "distributed"
            previous = out_dir / ("distributed" if is_distributed else f"single_p{process_id}")
            req = RunRequest.from_paths(
                params, output_dir=out_dir / ("restart_distributed" if is_distributed else f"restart_single_p{process_id}"),
                field_solver=solver, restart_dir=previous if is_distributed else previous / f"part_{single.run_result.state.step + 1}",
                field_solve_distribution="source_reduce" if is_distributed else "owner_broadcast",
                sharding="phi" if is_distributed else "single",
                distributed_backend="jax" if is_distributed else "local",
                jax_mode="distributed" if is_distributed else "single_host",
            )
            req = replace(req, run=replace(req.run, time_loop=replace(req.run.time_loop, start_from_checkpoint=True, n_timesteps=1)))
            resumed = run_case(req)
            assert dict(resumed.report.metadata)["all_finite"]
            if not is_distributed:
                reference_restart = resumed.run_result.state
            else:
                np.testing.assert_allclose(resumed.run_result.state.distribution, reference_restart.distribution[start:end], rtol=1.e-9, atol=1.e-11)
                for name in ("phi", "apar", "bpar", "epar"):
                    np.testing.assert_allclose(getattr(resumed.run_result.state.fields, name), getattr(reference_restart.fields, name)[start:end], rtol=1.e-9, atol=1.e-11)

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
