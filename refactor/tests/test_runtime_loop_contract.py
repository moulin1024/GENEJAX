from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from genejax_refactor.model import StaticModel
from genejax_refactor.runtime import RuntimePlan, run_steps, runtime_event_to_jsonable
from genejax_refactor.state import DynamicState


def test_run_steps_aggregates_step_results_and_events() -> None:
    calls = []
    initial_state = DynamicState(time=0.0, step=4, distribution=10)
    plan = RuntimePlan(static_model=StaticModel(), dt=0.5, stepper="fake")

    def fake_step_function(plan_arg, state_arg):
        calls.append((plan_arg, state_arg.step))
        next_state = DynamicState(
            time=state_arg.time + plan_arg.dt,
            step=state_arg.step + 1,
            distribution=state_arg.distribution + 1,
        )
        return SimpleNamespace(
            state=next_state,
            stage_diagnostics={"from_step": state_arg.step},
        )

    result = run_steps(
        plan,
        initial_state,
        num_steps=3,
        step_function=fake_step_function,
    )

    assert calls == [(plan, 4), (plan, 5), (plan, 6)]
    assert result.state.time == pytest.approx(1.5)
    assert result.state.step == 7
    assert result.state.distribution == 13
    assert [item.diagnostics for item in result.step_results] == [
        {"from_step": 4},
        {"from_step": 5},
        {"from_step": 6},
    ]
    assert [event.name for event in result.events] == [
        "run_started",
        "step_started",
        "step_finished",
        "step_started",
        "step_finished",
        "step_started",
        "step_finished",
        "run_finished",
    ]
    assert result.events[0].step == 4
    assert result.events[0].payload == {"time": 0.0, "steps": 3}
    assert result.events[-1].step == 7
    assert result.events[-1].payload == {"time": 1.5, "steps": 3}
    json.dumps([runtime_event_to_jsonable(event) for event in result.events])


def test_run_steps_allows_zero_steps() -> None:
    state = DynamicState(time=2.0, step=9, distribution="same")
    plan = RuntimePlan(static_model=StaticModel(), dt=0.25)

    result = run_steps(plan, state, num_steps=0, step_function=_unused_step_function)

    assert result.state is state
    assert result.step_results == ()
    assert [event.name for event in result.events] == ["run_started", "run_finished"]
    assert result.events[0].step == 9
    assert result.events[-1].step == 9


def test_run_steps_can_stream_without_retaining_step_states() -> None:
    initial_state = DynamicState(time=0.0, step=0, distribution=10)
    plan = RuntimePlan(static_model=StaticModel(), dt=0.5)
    streamed = []

    def fake_step_function(plan_arg, state_arg):
        return SimpleNamespace(
            state=DynamicState(
                time=state_arg.time + plan_arg.dt,
                step=state_arg.step + 1,
                distribution=state_arg.distribution + 1,
            ),
            stage_diagnostics={"from_step": state_arg.step},
        )

    result = run_steps(
        plan,
        initial_state,
        num_steps=3,
        step_function=fake_step_function,
        retain_step_results=False,
        step_callback=lambda step_result: streamed.append((step_result.state.step, step_result.state.distribution)),
    )

    assert result.state.step == 3
    assert result.state.distribution == 13
    assert result.step_results == ()
    assert streamed == [(1, 11), (2, 12), (3, 13)]
    assert [event.name for event in result.events] == [
        "run_started",
        "step_started",
        "step_finished",
        "step_started",
        "step_finished",
        "step_started",
        "step_finished",
        "run_finished",
    ]


def test_run_steps_rejects_negative_step_count() -> None:
    state = DynamicState(time=0.0, step=0, distribution=None)
    plan = RuntimePlan(static_model=StaticModel(), dt=0.25)

    with pytest.raises(ValueError, match="non-negative"):
        run_steps(plan, state, num_steps=-1, step_function=_unused_step_function)


def _unused_step_function(plan, state):
    raise AssertionError("step function should not be called")
