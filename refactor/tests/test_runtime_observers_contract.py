from __future__ import annotations

from types import SimpleNamespace

import pytest

from genejax_refactor.model import StaticModel
from genejax_refactor.runtime import ObserverSet, RuntimePlan, run_one_step, run_steps
from genejax_refactor.state import DynamicState


def test_run_one_step_dispatches_events_to_observers() -> None:
    observer = RecordingObserver()
    state = DynamicState(time=1.0, step=2, distribution="old")
    next_state = DynamicState(time=1.25, step=3, distribution="new")
    plan = RuntimePlan(static_model=StaticModel(), dt=0.25)

    def fake_step_function(plan_arg, state_arg):
        return SimpleNamespace(state=next_state, stage_diagnostics=None)

    result = run_one_step(
        plan,
        state,
        step_function=fake_step_function,
        observers=(observer,),
    )

    assert result.state is next_state
    assert [event.name for event in result.events] == ["step_started", "step_finished"]
    assert [event.name for event in observer.events] == ["step_started", "step_finished"]
    assert observer.events == list(result.events)


def test_run_steps_dispatches_complete_event_sequence() -> None:
    observer = RecordingObserver()
    state = DynamicState(time=0.0, step=0, distribution=0)
    plan = RuntimePlan(static_model=StaticModel(), dt=0.5)

    def fake_step_function(plan_arg, state_arg):
        return SimpleNamespace(
            state=DynamicState(
                time=state_arg.time + plan_arg.dt,
                step=state_arg.step + 1,
                distribution=state_arg.distribution + 1,
            ),
            stage_diagnostics={"step": state_arg.step},
        )

    result = run_steps(
        plan,
        state,
        num_steps=2,
        step_function=fake_step_function,
        observers=(observer,),
    )

    assert result.state.step == 2
    assert result.state.distribution == 2
    assert [event.name for event in observer.events] == [
        "run_started",
        "step_started",
        "step_finished",
        "step_started",
        "step_finished",
        "run_finished",
    ]
    assert observer.events == list(result.events)


def test_observer_set_closes_registered_observers() -> None:
    first = RecordingObserver()
    second = RecordingObserver()

    ObserverSet((first, second)).close()

    assert first.closed
    assert second.closed


def test_observer_errors_are_fail_fast() -> None:
    state = DynamicState(time=0.0, step=0, distribution="same")
    plan = RuntimePlan(static_model=StaticModel(), dt=0.25)
    observer = RaisingObserver()

    with pytest.raises(RuntimeError, match="observer failed"):
        run_one_step(
            plan,
            state,
            step_function=_unused_step_function,
            observers=(observer,),
        )


class RecordingObserver:
    def __init__(self) -> None:
        self.events = []
        self.closed = False

    def emit(self, event) -> None:
        self.events.append(event)

    def close(self) -> None:
        self.closed = True


class RaisingObserver:
    def emit(self, event) -> None:
        raise RuntimeError("observer failed")

    def close(self) -> None:
        pass


def _unused_step_function(plan, state):
    raise AssertionError("step function should not be called")
