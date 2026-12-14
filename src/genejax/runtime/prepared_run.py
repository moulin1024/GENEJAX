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
        plan.static_model.policies.get("field", {}).get("solver") not in {"gmg", "hypre"}
        or plan.execution.axis != "single"
        or plan.execution.backend != "local"
        or plan.execution.parts != 1
    ):
        raise ValueError("profiling currently requires single-layout GMG with a local backend")
    if plan.time_stepping_scheme not in {"rk4", "ferk4", "fe-lsrk54"}:
        raise ValueError("unsupported time stepping scheme")
    if plan.time_stepping_scheme == "ferk4" and (
        plan.static_model.policies.get("field", {}).get("solver") not in {"gmg", "hypre"}
        or plan.execution.axis not in {"single", "phi", "phi_species"}
        or (plan.execution.axis == "phi" and plan.execution.backend != "jax")
        or profile
    ):
        raise ValueError("ferk4 requires unprofiled GMG with single or JAX phi execution")
    resources = plan.resources or prepare_solver_resources(plan.static_model)
    if plan.execution.axis == "phi" and plan.execution.backend == "jax" and resources.induction_rhs_kernel is not None:
        from genejax.timestep.process_local_runner import (
            _local_kinetic_static_arrays,
            _process_local_runtime_context_for_state,
        )
        from genejax.timestep.shared_kernels import build_induction_rhs_kernel

        context = _process_local_runtime_context_for_state(plan.static_model, axis="phi", state=state)
        arrays = _local_kinetic_static_arrays(plan.static_model, context=context, axis="phi")
        resources = replace(resources, induction_rhs_kernel=build_induction_rhs_kernel(
            arrays["induction"], plan.static_model.plans["induction"],
        ))
    plan = replace(plan, resources=resources)
    model = plan.static_model
    from genejax.timestep.bounded_runner import supports_bounded
    bounded_supported = supports_bounded(model, plan.execution.axis, profile=profile)
    if plan.time_stepping_scheme == "fe-lsrk54" and (
        not bounded_supported or plan.memory_mode not in {"minimum", "bounded"} or plan.cache_endpoint_rhs):
        raise ValueError("fe-lsrk54 requires minimum or bounded execution without generic RHS caching")
    if plan.memory_mode in {"bounded", "minimum"} and not bounded_supported:
        raise ValueError("bounded memory requires unprofiled production GMG/BGK, single or phi_species, without prescribed sources")
    if bounded_supported and plan.memory_mode in {"auto", "bounded", "minimum"}:
        from genejax.timestep.bounded_runner import BoundedRkRunner

        runner_type = BoundedRkRunner
        if plan.time_stepping_scheme == "fe-lsrk54":
            from genejax.timestep.lsrk54_runner import FeLsrk54Runner
            runner_type = FeLsrk54Runner
        from genejax.model.policies import resolve_execution_policies

        runner = runner_type(
            model, resources=resources,
            layout=plan.device_sharding,
            cached_collog=plan.cached_collision_logarithm,
            cache_endpoint_rhs=plan.cache_endpoint_rhs,
            minimum_memory=plan.memory_mode == "minimum",
            policies=resolve_execution_policies(model=model),
        )
        mode = "minimum" if plan.memory_mode == "minimum" else "bounded"
        plan = replace(plan, stepper=runner, memory_mode=mode,
                       metadata=(*plan.metadata, ("memory_mode", mode),
                                 ("endpoint_rhs_cache", plan.cache_endpoint_rhs)))
        import jax
        if plan.device_sharding is not None:
            state = plan.device_sharding.place_state(state)
        else:
            state = replace(state, distribution=jax.device_put(state.distribution, runner.owner))
        return PreparedRun(plan=plan, step_function=step_function, state=state)
    if plan.execution.axis == "phi_species" and plan.time_stepping_scheme == "ferk4":
        raise ValueError("phi_species FERK4 requires bounded memory execution")
    plan = replace(plan, memory_mode="legacy")
    if plan.static_model.policies.get("field", {}).get("solver") in {"gmg", "hypre"}:
        runner_type = SectionedRk4Runner
        if plan.time_stepping_scheme == "ferk4":
            from genejax.timestep.ferk4_runner import Ferk4Runner

            runner_type = Ferk4Runner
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
