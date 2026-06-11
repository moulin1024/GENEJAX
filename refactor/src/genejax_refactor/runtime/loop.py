"""Runtime loop skeleton."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from genejax_refactor.runtime.events import runtime_event
from genejax_refactor.runtime.observers import ObserverSet, RuntimeObserver, as_observer_set
from genejax_refactor.runtime.step import run_one_step
from genejax_refactor.runtime.types import RuntimePlan, RuntimeRunResult, RuntimeStepResult
from genejax_refactor.state import DynamicState


def run_steps(
    plan: RuntimePlan,
    initial_state: DynamicState,
    *,
    num_steps: int,
    step_function: Callable[[RuntimePlan, DynamicState], Any],
    observers: Iterable[RuntimeObserver] | ObserverSet = (),
    retain_step_results: bool = True,
    step_callback: Callable[[RuntimeStepResult], None] | None = None,
) -> RuntimeRunResult:
    """Run ``num_steps`` injected timesteps and aggregate lifecycle events."""

    if num_steps < 0:
        raise ValueError("num_steps must be non-negative")

    observer_set = as_observer_set(observers)
    state = initial_state
    step_results: list[RuntimeStepResult] = []
    started = runtime_event(
        "run_started",
        step=initial_state.step,
        time=initial_state.time,
        steps=num_steps,
    )
    observer_set.emit(started)
    events = [started]

    for _ in range(num_steps):
        step_result = run_one_step(
            plan,
            state,
            step_function=step_function,
            observers=observer_set,
        )
        if retain_step_results:
            step_results.append(step_result)
        if step_callback is not None:
            step_callback(step_result)
        events.extend(step_result.events)
        state = step_result.state

    finished = runtime_event(
        "run_finished",
        step=state.step,
        time=state.time,
        steps=num_steps,
    )
    observer_set.emit(finished)
    events.append(finished)
    return RuntimeRunResult(
        state=state,
        step_results=tuple(step_results),
        events=tuple(events),
    )
