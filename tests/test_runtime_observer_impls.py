from __future__ import annotations

from types import SimpleNamespace

from genejax.model import StaticModel
from genejax.runtime import (
    EventCounter,
    EventRecorder,
    ObserverSet,
    RunRetention,
    RuntimePlan,
    run_steps,
)
from genejax.state import DynamicState


def test_event_recorder_matches_returned_runtime_events() -> None:
    recorder = EventRecorder()
    state = DynamicState(time=0.0, step=0, distribution=0)
    plan = RuntimePlan(static_model=StaticModel(), dt=0.5)

    result = run_steps(
        plan,
        state,
        retention=RunRetention(step_results=True, events=True),
        num_steps=2,
        step_function=_incrementing_step,
        observers=(recorder,),
    )

    assert recorder.snapshot() == result.events
    assert [event.name for event in recorder.events] == [
        "run_started",
        "step_started",
        "step_finished",
        "step_started",
        "step_finished",
        "run_finished",
    ]


def test_event_counter_returns_compact_summary() -> None:
    counter = EventCounter()
    state = DynamicState(time=1.0, step=5, distribution=0)
    plan = RuntimePlan(static_model=StaticModel(), dt=0.25)

    result = run_steps(
        plan,
        state,
        retention=RunRetention(step_results=True, events=True),
        num_steps=3,
        step_function=_incrementing_step,
        observers=(counter,),
    )
    summary = counter.summary()

    assert summary.total == len(result.events)
    assert dict(summary.counts) == {
        "run_started": 1,
        "step_started": 3,
        "step_finished": 3,
        "run_finished": 1,
    }
    assert summary.last_step == 8
    assert summary.last_time == 1.75


def test_close_marks_in_memory_observers_without_discarding_data() -> None:
    recorder = EventRecorder()
    counter = EventCounter()
    state = DynamicState(time=0.0, step=0, distribution=0)
    plan = RuntimePlan(static_model=StaticModel(), dt=1.0)

    result = run_steps(
        plan,
        state,
        retention=RunRetention(step_results=True, events=True),
        num_steps=1,
        step_function=_incrementing_step,
        observers=ObserverSet((recorder, counter)),
    )

    ObserverSet((recorder, counter)).close()

    assert recorder.closed
    assert counter.closed
    assert recorder.snapshot() == result.events
    assert counter.summary().total == len(result.events)


def _incrementing_step(plan, state):
    return SimpleNamespace(
        state=DynamicState(
            time=state.time + plan.dt,
            step=state.step + 1,
            distribution=state.distribution + 1,
        ),
        stage_diagnostics=None,
    )
