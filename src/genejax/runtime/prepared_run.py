"""Prepare run-owned solvers and stepping without mutating model configuration."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from genejax.runtime.types import RuntimePlan
from genejax.state import DynamicState
from genejax.timestep.preparation import prepare_solver_resources


@dataclass(frozen=True)
class PreparedRun:
    """A plan and step callable sharing one executable lifetime."""

    plan: RuntimePlan
    step_function: Callable[[RuntimePlan, DynamicState], Any]
    state: DynamicState


def prepare_run(plan: RuntimePlan, state: DynamicState, step_function, *, profile: bool = False) -> PreparedRun:
    """Bind compiled kernels and collision inputs once for this run."""
    from genejax.timestep.sectioned_runner import SectionedRk4Runner

    if profile and (
        plan.static_model.policies.get("field", {}).get("solver") != "gmg"
        or plan.execution.axis != "single"
        or plan.execution.backend != "local"
        or plan.execution.parts != 1
    ):
        raise ValueError("profiling currently requires single-layout GMG with a local backend")
    resources = plan.resources or prepare_solver_resources(plan.static_model)
    plan = replace(plan, resources=resources)
    if plan.static_model.policies.get("field", {}).get("solver") == "gmg":
        runner_type = SectionedRk4Runner
        if profile:
            from genejax.timestep.profiled_runner import ProfiledSectionedRk4Runner

            runner_type = ProfiledSectionedRk4Runner
        runner = runner_type(
            plan.static_model,
            cached_collog=plan.cached_collision_logarithm,
            resources=resources,
        )
        plan = replace(plan, stepper=runner)
    return PreparedRun(plan=plan, step_function=step_function, state=state)
