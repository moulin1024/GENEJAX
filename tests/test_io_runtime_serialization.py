from __future__ import annotations

import json
from types import SimpleNamespace

from genejax.io import serialize_runtime_events, serialize_runtime_report
from genejax.model import StaticModel
from genejax.runtime import (
    EventCounter,
    RunRetention,
    RuntimePlan,
    build_runtime_report,
    run_steps,
)
from genejax.state import DynamicState


def test_serialize_runtime_report_is_json_friendly() -> None:
    counter = EventCounter()
    run_result = run_steps(
        RuntimePlan(static_model=StaticModel(), dt=0.25),
        DynamicState(time=1.0, step=3, distribution=0),
        retention=RunRetention(step_results=True, events=True),
        num_steps=2,
        step_function=_incrementing_step,
        observers=(counter,),
    )
    report = build_runtime_report(
        run_result,
        event_summary=counter.summary(),
        metadata=(("opaque", object()),),
    )

    payload = serialize_runtime_report(report)

    assert payload["final_step"] == 5
    assert payload["final_time"] == 1.5
    assert payload["step_count"] == 2
    assert payload["event_count"] == 6
    assert payload["event_counts"] == [
        ["run_started", 1],
        ["step_started", 2],
        ["step_finished", 2],
        ["run_finished", 1],
    ]
    assert isinstance(payload["metadata"][0][1], str)
    json.dumps(payload)


def test_serialize_runtime_events_is_json_friendly() -> None:
    run_result = run_steps(
        RuntimePlan(static_model=StaticModel(), dt=1.0),
        DynamicState(time=0.0, step=0, distribution=0),
        retention=RunRetention(step_results=True, events=True),
        num_steps=1,
        step_function=_incrementing_step,
    )

    payload = serialize_runtime_events(run_result.events)

    assert [event["name"] for event in payload] == [
        "run_started",
        "step_started",
        "step_finished",
        "run_finished",
    ]
    assert payload[-1]["payload"] == {"time": 1.0, "steps": 1}
    json.dumps(payload)


def _incrementing_step(plan, state):
    return SimpleNamespace(
        state=DynamicState(
            time=state.time + plan.dt,
            step=state.step + 1,
            distribution=state.distribution + 1,
        ),
        stage_diagnostics=None,
    )
