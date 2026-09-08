import gc
import json
import weakref
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from genejax.model import StaticModel
from genejax.model.policies import FieldPolicy
from genejax.runtime import RunRetention, RuntimePlan, build_runtime_report, run_steps
from genejax.runtime.prepared_run import prepare_run
from genejax.runtime.resources import SolverResources
from genejax.state import DynamicState
from genejax.workflows import RunRequest, run_case
from test_run_workflow import _write_case


def test_bounded_history_releases_old_states_and_preserves_restart_counts():
    refs = []
    initial = DynamicState(time=2.0, step=7, distribution=np.zeros(128))

    def step(plan, state):
        next_state = replace(
            state,
            time=state.time + plan.dt,
            step=state.step + 1,
            distribution=state.distribution + 1,
        )
        refs.append(weakref.ref(next_state))
        return SimpleNamespace(state=next_state, stage_diagnostics=None)

    result = run_steps(
        RuntimePlan(StaticModel(), dt=0.5), initial, num_steps=100, step_function=step
    )
    gc.collect()
    assert sum(ref() is not None for ref in refs) == 1
    assert result.step_results == result.events == ()
    report = build_runtime_report(result)
    assert (report.step_count, report.final_step, report.final_time, report.event_count) == (
        100,
        107,
        52.0,
        202,
    )


def test_zero_steps_has_summary_without_history():
    state = DynamicState(time=2.0, step=7, distribution=None)
    result = run_steps(
        RuntimePlan(StaticModel(), dt=0.5),
        state,
        num_steps=0,
        step_function=lambda *_: pytest.fail("unexpected step"),
    )
    assert result.state is state
    assert build_runtime_report(result).step_count == 0
    assert build_runtime_report(result).event_count == 2


def test_prepared_runs_isolate_collision_data_and_do_not_mutate_policy(monkeypatch):
    import genejax.timestep.sectioned_runner as module
    from genejax.field_solver.stage import GMGPolicy

    class Runner:
        def __init__(self, model, *, cached_collog, resources):
            self.collog = cached_collog
            self.cached_collog = cached_collog
            self.static_model = model

        def step(self, plan, state):
            return state.distribution + self.collog

    monkeypatch.setattr(module, "SectionedRk4Runner", Runner)
    policy = FieldPolicy(solver="gmg", policy=GMGPolicy())
    model = StaticModel(policies={"field": policy})
    state = DynamicState(time=0.0, step=0, distribution=10.0)

    def step(plan, state):
        return module.sectioned_rk4_runner_for_plan(plan).step(plan, state)

    first = prepare_run(
        RuntimePlan(model, 0.1, cached_collision_logarithm=1.0, resources=SolverResources()),
        state,
        step,
    )
    second = prepare_run(
        RuntimePlan(model, 0.1, cached_collision_logarithm=2.0, resources=SolverResources()),
        state,
        step,
    )
    assert first.plan.stepper is not second.plan.stepper
    assert first.step_function(first.plan, state) == 11.0
    assert second.step_function(second.plan, state) == 12.0
    assert first.step_function(first.plan, state) == 11.0
    with pytest.raises(ValueError, match="prepare the run again"):
        first.step_function(replace(first.plan, cached_collision_logarithm=3.), state)
    assert dict(model.policies) == {"field": policy}
    with pytest.raises(TypeError):
        model.policies["field"] = {}
    with pytest.raises(TypeError):
        StaticModel(policies={"field": {"runner": lambda: None}})


@pytest.mark.parametrize("solver", ["direct", "gmg"])
def test_streamed_workflow_matches_retained_history(tmp_path, solver):
    params = _write_case(tmp_path, n_timesteps=3)
    if solver == "gmg":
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

    request = RunRequest.from_paths(params, field_solver=solver, output_dir=tmp_path / "streamed")
    streamed = run_case(request)
    retained = run_case(
        replace(request, paths=replace(request.paths, output_dir=tmp_path / "retained")),
        retention=RunRetention(step_results=True, events=True),
    )
    assert streamed.run_result.step_results == streamed.run_result.events == ()
    assert len(retained.run_result.step_results) == 3
    np.testing.assert_allclose(
        streamed.run_result.state.distribution, retained.run_result.state.distribution, rtol=1e-10
    )
    assert streamed.report.event_count == len(retained.run_result.events) == 8
    assert json.loads((streamed.output_dir / "events.json").read_text()) == json.loads(
        (retained.output_dir / "events.json").read_text()
    )
    assert not (streamed.output_dir / "events.json.partial").exists()
    assert [item["kind"] for item in streamed.output_manifest] == [
        item["kind"] for item in retained.output_manifest
    ]
    # Checkpoints were written exactly once, including initial output.
    paths = [item["path"] for item in streamed.output_manifest if item["kind"] == "checkpoint"]
    assert len(paths) == len(set(paths)) == 4


@pytest.mark.parametrize("failure", ["step", "output"])
def test_workflow_failure_keeps_prior_checkpoint_and_partial_events(tmp_path, monkeypatch, failure):
    import genejax.workflows.execution as execution

    params = _write_case(tmp_path, n_timesteps=3)
    request = RunRequest.from_paths(params, field_solver="direct", output_dir=tmp_path / "out")
    if failure == "step":
        original = execution.step_direct_case

        def step(plan, state):
            if state.step == 1:
                assert (request.paths.output_dir / "part_2" / "checkpoint_1.nc").exists()
                raise RuntimeError("injected failure")
            return original(plan, state)

        monkeypatch.setattr(execution, "step_direct_case", step)
    else:
        original = execution.write_step_outputs

        def write(request, state, **kwargs):
            if state.step == 2:
                raise RuntimeError("injected failure")
            return original(request, state, **kwargs)

        monkeypatch.setattr(execution, "write_step_outputs", write)
    with pytest.raises(RuntimeError, match="injected failure"):
        run_case(request)
    assert (request.paths.output_dir / "part_2" / "checkpoint_1.nc").exists()
    assert not (request.paths.output_dir / "events.json").exists()
    assert not (request.paths.output_dir / "genejax_run_summary.json").exists()
    partial = request.paths.output_dir / "events.json.partial"
    assert partial.exists()
    assert "run_finished" not in partial.read_text()
    # Cleanup has closed the stream, so its partial artifact can be renamed.
    partial.rename(partial.with_suffix(".failed"))


def test_shared_rk_schedule_preserves_stage_times_and_field_guesses():
    from genejax.timestep.schedule import run_rk4_schedule

    state = DynamicState(time=2.0, step=3, distribution=1.0)
    seen = []

    def evaluate(distribution, time, index, guess):
        seen.append((time, guess.epar))
        return distribution, SimpleNamespace(epar=index), index

    def finish(next_state, guess):
        assert guess.epar == next_state.fields.epar == 4
        return next_state

    result = run_rk4_schedule(
        state,
        0.2,
        initial_guess=SimpleNamespace(epar=0),
        evaluate=evaluate,
        update=lambda base, derivative, scale, index, kind: base + scale * derivative,
        finish=finish,
    )
    assert seen == [(2.0, 0), (2.1, 1), (2.1, 2), (2.2, 3)]
    assert result.state.step == 4
    assert result.stage_diagnostics == (1, 2, 3, 4)
    assert abs(result.state.distribution - np.exp(0.2)) < 3e-6


@pytest.mark.parametrize("steps", [0, 3])
def test_zero_and_sparse_output_cadence(tmp_path, steps):
    params = _write_case(tmp_path, n_timesteps=steps)
    params.write_text(
        params.read_text()
        .replace("steps_diagnostics = 1", "steps_diagnostics = 2")
        .replace("steps_checkpoint = 1", "steps_checkpoint = 2")
    )
    result = run_case(
        RunRequest.from_paths(params, field_solver="direct", output_dir=tmp_path / "out")
    )
    assert result.report.step_count == steps
    assert result.report.event_count == 2 + 2 * steps
    checkpoints = [item for item in result.output_manifest if item["kind"] == "checkpoint"]
    assert len(checkpoints) == (1 if steps == 0 else 2)
    assert result.run_result.step_results == ()
