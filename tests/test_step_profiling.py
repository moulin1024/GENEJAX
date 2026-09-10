import json
from dataclasses import replace

import numpy as np
import pytest

from genejax.io.profiling import write_step_profile
from genejax.runtime.profiling import COMPONENTS, StepProfiler
from genejax.workflows import RunRequest, run_case
from test_run_workflow import _write_case


def test_profile_matches_fused_run_and_records_components(tmp_path):
    params = _write_case(tmp_path, n_timesteps=2, deterministic_noise=True)
    from netCDF4 import Dataset

    params.write_text(params.read_text().replace("n_levels = 1", "n_levels = 2"))
    with Dataset(tmp_path / "mesh.nc", "a") as ds:
        plane = ds["multigrid/multigrid_plane001"]
        fine = plane["mesh_lvl_001"]
        coarse = plane.createGroup("mesh_lvl_002")
        coarse.setncattr("spacing_f", 2.0)
        coarse.createDimension("n_points", 9)
        for name in ("cart_i", "cart_j", "pinfo"):
            coarse.createVariable(name, "i4", ("n_points",))[:] = fine[name][:]
        for name, size in [
            ("restriction_lvl_001_to_002", 9),
            ("restriction_inner_lvl_001_to_002", 1),
            ("prolongation_lvl_002_to_001", 9),
        ]:
            transfer = plane.createGroup(name)
            transfer.createDimension("rows", size + 1)
            transfer.createDimension("nnz", size)
            transfer.createVariable("i", "i4", ("rows",))[:] = np.arange(1, size + 2)
            transfer.createVariable("j", "i4", ("nnz",))[:] = np.arange(1, size + 1)
            transfer.createVariable("val", "f8", ("nnz",))[:] = np.ones(size)
    request = RunRequest.from_paths(params, output_dir=tmp_path / "normal")
    normal = run_case(request)
    profiled = run_case(replace(
        request, profile=True, profile_warmup_steps=1,
        paths=replace(request.paths, output_dir=tmp_path / "profiled"),
    ))
    np.testing.assert_allclose(
        profiled.run_result.state.distribution, normal.run_result.state.distribution,
        rtol=1e-10, atol=1e-12,
    )
    for name in ("phi", "apar", "bpar", "epar"):
        np.testing.assert_allclose(
            getattr(profiled.run_result.state.fields, name),
            getattr(normal.run_result.state.fields, name), rtol=1e-10, atol=1e-12,
        )
    assert not (normal.output_dir / "profile.json").exists()
    report = json.loads((profiled.output_dir / "profile.json").read_text())
    assert report["completed_steps"] == 2
    assert report["measured_steps"] == 1
    assert [row["warmup"] for row in report["steps"]] == [True, False]
    for row in report["steps"]:
        assert row["calls"] == dict(
            static_rhs_collision=4, maxwell_solver=5, ohm_solver=4, exchange=0,
            maxwell_inputs_stage=4, maxwell_inputs_endpoint=1, ohm_inputs=4,
            induction_rhs=4, rk_stage_update=3, rk_accumulation_initial=1,
            rk_accumulation_update=3, input_synchronization=33,
        )
        assert row["seconds"]["exchange"] == 0
        assert all(value >= 0 for value in row["seconds"].values())
        assert sum(row["seconds"][name] for name in (*COMPONENTS, "rest")) == pytest.approx(row["seconds"]["total"])
    assert report["summary"]["total"]["mean"] == report["steps"][1]["seconds"]["total"]


@pytest.mark.parametrize("options", [
    {"field_solver": "direct"}, {"sharding": "phi"}, {"profile_warmup_steps": -1},
])
def test_profile_rejects_unsupported_requests(tmp_path, options):
    with pytest.raises(ValueError, match="profil"):
        RunRequest.from_paths(_write_case(tmp_path), profile=True, **options)


def test_profile_empty_summary_does_not_invent_measurements(tmp_path):
    output = tmp_path / "profile.json"
    write_step_profile(output, [], warmup_steps=3)
    report = json.loads(output.read_text())
    assert report["summary"] is None
    assert report["measured_steps"] == 0
    assert report["steps"] == []


def test_profiler_waits_for_outputs_and_excludes_input_wait(monkeypatch):
    from dataclasses import dataclass
    from types import SimpleNamespace

    import genejax.runtime.profiling as module

    clock = [0.0]
    monkeypatch.setattr(module, "perf_counter", lambda: clock[0])

    class Pending:
        def __init__(self, delay):
            self.delay = delay

        def block_until_ready(self):
            clock[0] += self.delay
            self.delay = 0

    @dataclass
    class Record:
        array: object

    profiler = StepProfiler()

    def kernel(inputs):
        clock[0] += 2
        return Record(Pending(3))

    timed = profiler.measure("static_rhs_collision", kernel)
    state = SimpleNamespace(distribution=Pending(100), fields=None)

    def step(plan, state):
        output = timed(Record(Pending(7)))
        return SimpleNamespace(state=SimpleNamespace(
            distribution=output.array, fields=None, step=1, time=0.1,
        ))

    profiler.step(step, None, state)
    seconds = profiler.records[0]["seconds"]
    assert seconds["static_rhs_collision"] == 5
    assert seconds["input_synchronization"] == 7
    assert seconds["rest"] == 0
    assert seconds["total"] == 12
    assert not profiler.active


def test_profile_cli_flags(monkeypatch):
    import sys

    from genejax.cli.run import parse_args

    monkeypatch.setattr(sys, "argv", ["genejax-run", "params_in.txt", "--profile", "--profile-warmup-steps", "2"])
    args = parse_args()
    assert args.profile and args.profile_warmup_steps == 2


def test_prepare_rejects_unsupported_profile_before_allocating_resources():
    from genejax.model import StaticModel
    from genejax.runtime import RuntimePlan
    from genejax.runtime.prepared_run import prepare_run
    from genejax.state import DynamicState

    with pytest.raises(ValueError, match="profiling"):
        prepare_run(RuntimePlan(StaticModel(), dt=0.1), DynamicState(time=0.0, step=0, distribution=None), None, profile=True)


def test_profiler_does_not_record_incomplete_steps():
    from types import SimpleNamespace

    profiler = StepProfiler()

    def fail(plan, state):
        raise RuntimeError("failed solve")

    with pytest.raises(RuntimeError, match="failed solve"):
        profiler.step(fail, None, SimpleNamespace(distribution=None, fields=None))
    assert profiler.records == []
    assert not profiler.active
