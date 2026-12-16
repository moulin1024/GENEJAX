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


def prepare_run(
    plan: RuntimePlan,
    state: DynamicState,
    step_function,
    *,
    profile: bool = False,
    stage_bundle: Any | None = None,
) -> PreparedRun:
    """Bind compiled kernels and collision inputs once for this run."""
    if plan.time_stepping_scheme not in {"rk4", "ferk4", "fe-lsrk54"}:
        raise ValueError("unsupported time stepping scheme")
    resources = plan.resources or prepare_solver_resources(plan.static_model)
    plan = replace(plan, resources=resources)
    model = plan.static_model
    solver = model.policies.get("field", {}).get("solver")

    if solver == "hypre":
        from genejax.model.policies import resolve_execution_policies
        from genejax.timestep.bounded_runner import BoundedRkRunner, supports_bounded

        if not supports_bounded(model, plan.execution.axis, profile=profile):
            raise ValueError(
                "HYPRE execution requires production BGK physics on single or phi_species layout"
            )
        if plan.time_stepping_scheme == "fe-lsrk54" and (
            plan.memory_mode not in {"minimum", "bounded"} or plan.cache_endpoint_rhs
        ):
            raise ValueError(
                "fe-lsrk54 requires minimum or bounded execution without generic RHS caching"
            )
        runner_type = BoundedRkRunner
        if plan.time_stepping_scheme == "fe-lsrk54":
            from genejax.timestep.lsrk54_runner import FeLsrk54Runner

            runner_type = FeLsrk54Runner
        runner = runner_type(
            model,
            resources=resources,
            layout=plan.device_sharding,
            cached_collog=plan.cached_collision_logarithm,
            cache_endpoint_rhs=plan.cache_endpoint_rhs,
            minimum_memory=plan.memory_mode == "minimum",
            policies=resolve_execution_policies(model=model),
            profile=profile,
            bundle=stage_bundle,
        )
        layout = getattr(runner, "layout", None)
        if layout is not None:
            state = layout.place_state(state)
        else:
            import jax

            state = replace(state, distribution=jax.device_put(state.distribution, runner.owner))
        if plan.cached_collision_logarithm is None and getattr(
            getattr(runner, "tiles", None), "has_collision", False
        ):
            collog_src = (
                state.distribution
                if model.prescribed_sources is None
                else layout.place_array(
                    model.prescribed_sources.initial_distribution(),
                    layout.distribution,
                )
            )
            collog = runner.tiles.coulomb_log(collog_src)
            runner.tiles.set_cached_collog(collog)
            runner.cached_collog = collog
            plan = replace(plan, cached_collision_logarithm=collog)
        mode = "minimum" if plan.memory_mode == "minimum" else "bounded"
        plan = replace(
            plan,
            stepper=runner,
            memory_mode=mode,
            metadata=(
                *plan.metadata,
                ("memory_mode", mode),
                ("endpoint_rhs_cache", plan.cache_endpoint_rhs),
            ),
        )
        return PreparedRun(plan=plan, step_function=step_function, state=state)

    if profile:
        raise ValueError("profiling requires HYPRE execution")
    if plan.time_stepping_scheme != "rk4":
        raise ValueError("direct field solver supports only rk4")
    return PreparedRun(plan=plan, step_function=step_function, state=state)
