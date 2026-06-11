from __future__ import annotations

import os

import pytest

from genejax_refactor.backend.jax_process import current_jax_process_context
from genejax_refactor.workflows import RunRequest, run_case
from test_run_workflow import _relative_l2, _write_case


@pytest.mark.jax_distributed
@pytest.mark.parametrize("axis", ["phi", "vp", "mu", "sp"])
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
    assert report["process_local_axis"] == ("v_parallel" if axis == "vp" else "species" if axis == "sp" else axis)
    assert _relative_l2(distributed.run_result.state.distribution, single.run_result.state.distribution) <= 1.0e-10
    if jax.process_index() == 0:
        assert (tmp_path / "distributed" / "genejax_refactor_run_summary.json").exists()
    else:
        assert not (tmp_path / "distributed" / "genejax_refactor_run_summary.json").exists()
