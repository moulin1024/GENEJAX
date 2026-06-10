from __future__ import annotations

import json
from types import SimpleNamespace

from genejax_refactor.model import StaticModel
from genejax_refactor.runtime import (
    RuntimePlan,
    run_one_step,
    runtime_event,
    runtime_event_to_jsonable,
)
from genejax_refactor.state import DynamicState


def test_run_one_step_emits_events_and_preserves_diagnostics() -> None:
    calls = []
    state = DynamicState(time=1.25, step=7, distribution="distribution")
    next_state = DynamicState(time=1.5, step=8, distribution="next")
    diagnostics = {"stages": (1, 2, 3, 4)}
    plan = RuntimePlan(static_model=StaticModel(), dt=0.25, stepper="rk4")

    def fake_step_function(plan_arg, state_arg):
        calls.append((plan_arg, state_arg))
        return SimpleNamespace(state=next_state, stage_diagnostics=diagnostics)

    result = run_one_step(plan, state, step_function=fake_step_function)

    assert calls == [(plan, state)]
    assert result.state is next_state
    assert result.diagnostics is diagnostics
    assert [event.name for event in result.events] == ["step_started", "step_finished"]
    assert result.events[0].step == 7
    assert result.events[0].payload == {"time": 1.25}
    assert result.events[1].step == 8
    assert result.events[1].payload == {"time": 1.5}


def test_runtime_event_to_jsonable_handles_nested_payloads() -> None:
    event = runtime_event(
        "step_finished",
        step=3,
        scalar=1.25,
        values=(1, 2),
        opaque=object(),
    )

    payload = runtime_event_to_jsonable(event)

    assert payload["name"] == "step_finished"
    assert payload["step"] == 3
    assert payload["payload"]["scalar"] == 1.25
    assert payload["payload"]["values"] == [1, 2]
    assert isinstance(payload["payload"]["opaque"], str)
    json.dumps(payload)
