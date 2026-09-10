"""Synchronized, run-owned timestep measurements; no output or physics code."""

from dataclasses import fields, is_dataclass
from functools import wraps
from time import perf_counter

COMPONENTS = (
    "static_rhs_collision", "exchange", "maxwell_solver", "ohm_solver",
    "maxwell_inputs_stage", "maxwell_inputs_endpoint", "ohm_inputs",
    "induction_rhs", "rk_stage_update", "rk_accumulation_initial",
    "rk_accumulation_update", "input_synchronization",
)


def synchronize(value):
    """Wait for arrays nested in solver records, including non-pytree dataclasses."""
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            synchronize(getattr(value, field.name))
    elif isinstance(value, dict):
        for item in value.values():
            synchronize(item)
    elif isinstance(value, (tuple, list)):
        for item in value:
            synchronize(item)


class StepProfiler:
    """Accumulate non-overlapping component wall times for completed steps."""

    def __init__(self):
        self.records = []
        self.active = False
        self.seconds = {}
        self.calls = {}

    def measure(self, name, function):
        @wraps(function)
        def measured(*args, **kwargs):
            if not self.active:
                return function(*args, **kwargs)
            # Pending work producing the inputs belongs to the preceding section.
            wait_start = perf_counter()
            synchronize((args, kwargs))
            start = perf_counter()
            self.seconds["input_synchronization"] += start - wait_start
            self.calls["input_synchronization"] += 1
            result = function(*args, **kwargs)
            synchronize(result)
            self.seconds[name] += perf_counter() - start
            self.calls[name] += 1
            return result

        return measured

    def step(self, function, plan, state):
        synchronize((state.distribution, state.fields))
        self.seconds = dict.fromkeys(COMPONENTS, 0.0)
        self.calls = dict.fromkeys(COMPONENTS, 0)
        self.active = True
        start = perf_counter()
        try:
            result = function(plan, state)
            synchronize((result.state.distribution, result.state.fields))
            total = perf_counter() - start
        finally:
            self.active = False
        self.records.append({
            "step": int(result.state.step),
            "time": float(result.state.time),
            "seconds": {**self.seconds, "rest": total - sum(self.seconds.values()), "total": total},
            "calls": dict(self.calls),
        })
        return result
