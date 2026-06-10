"""Runtime step runner skeleton."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from genejax_refactor.runtime.events import runtime_event
from genejax_refactor.runtime.observers import ObserverSet, RuntimeObserver, as_observer_set
from genejax_refactor.runtime.types import RuntimePlan, RuntimeStepResult
from genejax_refactor.state import DynamicState


def run_one_step(
    plan: RuntimePlan,
    state: DynamicState,
    *,
    step_function: Callable[[RuntimePlan, DynamicState], Any],
    observers: Iterable[RuntimeObserver] | ObserverSet = (),
) -> RuntimeStepResult:
    """Run one injected timestep and emit lifecycle events."""

    observer_set = as_observer_set(observers)
    start = runtime_event("step_started", step=state.step, time=state.time)
    observer_set.emit(start)
    step_result = step_function(plan, state)
    next_state = step_result.state
    finish = runtime_event(
        "step_finished",
        step=next_state.step,
        time=next_state.time,
    )
    observer_set.emit(finish)
    return RuntimeStepResult(
        state=next_state,
        diagnostics=step_result.stage_diagnostics,
        events=(start, finish),
    )
