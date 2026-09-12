"""Runtime loop skeleton."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from genejax.runtime.events import runtime_event
from genejax.runtime.observers import (
    EventCounter,
    ObserverSet,
    RuntimeObserver,
    as_observer_set,
)
from genejax.runtime.step import run_one_step
from genejax.runtime.types import (
    DEFAULT_RETENTION,
    RunRetention,
    RuntimePlan,
    RuntimeRunResult,
    RuntimeStepResult,
)
from genejax.state import DynamicState


def run_steps(
    plan: RuntimePlan,
    initial_state: DynamicState | Callable[[], DynamicState],
    *,
    num_steps: int,
    step_function: Callable[[RuntimePlan, DynamicState], Any],
    observers: Iterable[RuntimeObserver] | ObserverSet = (),
    retention: RunRetention = DEFAULT_RETENTION,
    step_callback: Callable[[RuntimeStepResult], None] | None = None,
) -> RuntimeRunResult:
    """Run ``num_steps`` injected timesteps and aggregate lifecycle events."""

    if num_steps < 0:
        raise ValueError("num_steps must be non-negative")
    if retention.step_results and getattr(getattr(plan, "stepper", None), "consumes_distribution", False):
        raise ValueError("consuming low-storage stepping cannot retain step_results; write snapshots in step_callback")

    counter = EventCounter()
    observer_set = ObserverSet((*as_observer_set(observers).observers, counter))
    # A factory lets production transfer ownership without a caller frame
    # retaining the initial distribution throughout the run.
    state = initial_state() if callable(initial_state) else initial_state
    initial_state = None
    step_results: list[RuntimeStepResult] = []
    started = runtime_event(
        "run_started",
        step=state.step,
        time=state.time,
        steps=num_steps,
    )
    observer_set.emit(started)
    events = [started] if retention.events else []

    for _ in range(num_steps):
        step_result = run_one_step(
            plan,
            state,
            step_function=step_function,
            observers=observer_set,
        )
        if retention.step_results:
            step_results.append(step_result)
        if step_callback is not None:
            step_callback(step_result)
        if retention.events:
            events.extend(step_result.events)
        state = step_result.state

    finished = runtime_event(
        "run_finished",
        step=state.step,
        time=state.time,
        steps=num_steps,
    )
    observer_set.emit(finished)
    if retention.events:
        events.append(finished)
    return RuntimeRunResult(
        state=state,
        step_results=tuple(step_results),
        events=tuple(events),
        completed_steps=num_steps,
        event_summary=counter.summary(),
    )
