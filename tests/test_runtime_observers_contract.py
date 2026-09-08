from __future__ import annotations


import pytest

from genejax.model import StaticModel
from genejax.runtime import ObserverSet, RuntimePlan, run_one_step
from genejax.state import DynamicState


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
