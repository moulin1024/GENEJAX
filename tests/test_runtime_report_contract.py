from __future__ import annotations

import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np

from genejax.backend import CommunicationAdapterResult, LoweredArray
from genejax.backend.types import LoweredCommunicationAction
from genejax.model import StaticModel
from genejax.runtime import (
    EventCounter,
    RunRetention,
    RuntimePlan,
    build_runtime_report,
    build_stage_communication_report,
    run_steps,
)
from genejax.sharding import AppliedCommunicationContext
from genejax.state import DynamicState


def test_build_runtime_report_from_event_summary() -> None:
    counter = EventCounter()
    state = DynamicState(time=1.0, step=4, distribution=0)
    plan = RuntimePlan(static_model=StaticModel(), dt=0.25)

    run_result = run_steps(
        plan,
        state,
        retention=RunRetention(step_results=True, events=True),
        num_steps=2,
        step_function=_incrementing_step,
        observers=(counter,),
    )
    report = build_runtime_report(
        run_result,
        event_summary=counter.summary(),
        metadata=(("case", "fake"),),
    )

    assert report.final_step == 6
    assert report.final_time == 1.5
    assert report.step_count == 2
    assert report.event_count == 6
    assert dict(report.event_counts) == {
        "run_started": 1,
        "step_started": 2,
        "step_finished": 2,
        "run_finished": 1,
    }
    assert report.metadata == (("case", "fake"),)
    json.dumps(asdict(report))


def test_build_runtime_report_can_derive_event_summary_from_run_result() -> None:
    state = DynamicState(time=0.0, step=0, distribution=0)
    plan = RuntimePlan(static_model=StaticModel(), dt=1.0)

    run_result = run_steps(
        plan,
        state,
        retention=RunRetention(step_results=True, events=True),
        num_steps=1,
        step_function=_incrementing_step,
    )
    report = build_runtime_report(run_result)

    assert report.final_step == 1
    assert report.final_time == 1.0
    assert report.step_count == 1
    assert report.event_count == len(run_result.events)
    assert dict(report.event_counts) == {
        "run_started": 1,
        "step_started": 1,
        "step_finished": 1,
        "run_finished": 1,
    }


def test_runtime_report_excludes_dynamic_payload_arrays() -> None:
    distribution = object()
    state = DynamicState(time=0.0, step=0, distribution=distribution)
    plan = RuntimePlan(static_model=StaticModel(), dt=1.0)

    run_result = run_steps(
        plan,
        state,
        retention=RunRetention(step_results=True, events=True),
        num_steps=0,
        step_function=_unused_step_function,
    )
    report_payload = asdict(build_runtime_report(run_result))

    assert distribution not in report_payload.values()
    json.dumps(report_payload)


def test_stage_communication_report_is_json_friendly() -> None:
    action = LoweredCommunicationAction(
        kind="gather",
        axis="phi",
        payload=(("target", "all"),),
    )
    gathered = LoweredArray(
        name="distribution",
        storage="global",
        axis_names=("phi",),
        global_shape=(8,),
        local_shape=(8,),
        payload=np.arange(8),
    )
    adapter_result = CommunicationAdapterResult(
        action=action,
        output=gathered,
        output_storage="global",
        output_shape=(8,),
        metadata=(("operation", "local_gather"),),
    )
    report = build_stage_communication_report(
        2,
        required_actions=(action,),
        results=(adapter_result,),
        applied=AppliedCommunicationContext(field_solver_input=gathered),
    )

    assert report.stage_index == 2
    assert report.required_actions[0].kind == "gather"
    assert report.executed_actions[0].output_shape == (8,)
    assert report.applied.field_solver_input_shape == (8,)
    json.dumps(asdict(report))


def _incrementing_step(plan, state):
    return SimpleNamespace(
        state=DynamicState(
            time=state.time + plan.dt,
            step=state.step + 1,
            distribution=state.distribution + 1,
        ),
        stage_diagnostics=None,
    )


def _unused_step_function(plan, state):
    raise AssertionError("step function should not be called")
