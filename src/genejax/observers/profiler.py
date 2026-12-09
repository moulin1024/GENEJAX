"""Section-level StepProfiler attachment shared across profiled RK runners."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from genejax.runtime.profiling import StepProfiler

SECTION_ATTRIBUTES: tuple[tuple[str, str], ...] = (
    ("field_solver", "maxwell_solver"),
    ("ohm_solver", "ohm_solver"),
    ("pre_dynamic_kernel", "static_rhs_collision"),
    ("_field_inputs", "maxwell_inputs_stage"),
    ("ohm_input_runner", "ohm_inputs"),
    ("total_rhs_kernel", "induction_rhs"),
    ("stage_update_kernel", "rk_stage_update"),
    ("state_update_kernel", "rk_accumulation_initial"),
    ("accumulated_update_kernel", "rk_accumulation_update"),
)


def attach_section_profiler(
    runner: Any,
    *,
    endpoint_input_builder: Callable[..., Any] | None = None,
    profiler: StepProfiler | None = None,
) -> StepProfiler:
    """Wrap standard sectioned RK runner callables with one ``StepProfiler``."""

    active_profiler = StepProfiler() if profiler is None else profiler
    runner.profiler = active_profiler
    for attribute, component in SECTION_ATTRIBUTES:
        setattr(runner, attribute, active_profiler.measure(component, getattr(runner, attribute)))
    if endpoint_input_builder is not None:
        runner.endpoint_input_builder = active_profiler.measure(
            "maxwell_inputs_endpoint",
            endpoint_input_builder,
        )
    return active_profiler
