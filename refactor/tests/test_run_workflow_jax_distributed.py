from __future__ import annotations

import os

import numpy as np
import pytest

from genejax_refactor.backend.jax_process import current_jax_process_context
from genejax_refactor.workflows import RunRequest, run_case
from test_run_workflow import _slice_distribution_axis, _write_case


@pytest.mark.jax_distributed
@pytest.mark.parametrize("axis", ["phi", "v_parallel", "mu", "species"])
def test_jax_distributed_smoke_requires_explicit_environment(tmp_path, axis: str) -> None:
    if os.environ.get("JAX_DISTRIBUTED") != "1":
        pytest.skip("set JAX_DISTRIBUTED=1 to run JAX distributed smoke tests")
    jax = pytest.importorskip("jax")
    context = current_jax_process_context(mode="distributed")
    metadata = dict(context.metadata())

    assert jax.process_count() >= 1
    assert 0 <= jax.process_index() < jax.process_count()
    assert context.process_index == jax.process_index()
    assert context.process_count == jax.process_count()
    assert metadata["primary_writer"] == (jax.process_index() == 0)

    params = _write_case(tmp_path, n_timesteps=1)
    single = run_case(
        RunRequest.from_paths(params, output_dir=tmp_path / "single", field_solver="direct")
    )
    distributed = run_case(
        RunRequest.from_paths(
            params,
            output_dir=tmp_path / "distributed",
            field_solver="direct",
            field_solve_distribution="source_reduce",
            sharding=axis,
            distributed_backend="jax",
            jax_mode="distributed",
        )
    )

    report = dict(distributed.report.metadata)
    assert report["jax_process_index"] == jax.process_index()
    assert report["jax_process_count"] == jax.process_count()
    assert report["primary_writer"] == (jax.process_index() == 0)
    assert report["runtime_storage"] == "process_local"
    assert report["distribution_storage"] == "process_local"
    assert report["output_distribution"] == "sharded"
    assert report["global_distribution_gather_count"] == 0
    assert report["process_local_axis"] == axis
    assert distributed.run_result.step_results == ()
    start, end = report["process_local_slice"]
    np.testing.assert_allclose(
        distributed.run_result.state.distribution,
        _slice_distribution_axis(single.run_result.state.distribution, axis, start, end),
        rtol=1.0e-10,
        atol=1.0e-12,
    )
    if jax.process_index() == 0:
        assert (tmp_path / "distributed" / "genejax_refactor_run_summary.json").exists()
    else:
        assert not (tmp_path / "distributed" / "genejax_refactor_run_summary.json").exists()
    rank_root = tmp_path / "distributed" / f"rank_{jax.process_index():05d}"
    assert (rank_root / "part_1" / "checkpoint_1.nc").exists()
    assert (rank_root / "manifest.json").exists()
