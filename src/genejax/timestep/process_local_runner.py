"""Process-local timestep runners for distributed direct runtime paths."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp

from genejax.backend import jax_process_halo_axis_array
from genejax.field_solver.distributed import (
    compute_local_maxwell_source,
    compute_local_ohm_source,
)
from genejax.field_solver.inputs import MaxwellFieldInputs
from genejax.field_solver.ohm import build_ohm_inputs_from_dfdvp
from genejax.field_solver.runtime import (
    field_initial_guess_from_outputs,
    field_initial_guess_from_state,
    field_solver_for_model,
)
from genejax.field_solver.stage import FieldSolveOutputs
from genejax.kinetic import build_pre_dynamic_kinetic_rhs
from genejax.model import StageContext
from genejax.numerics.time_integration import StepResult
from genejax.runtime import RuntimePlan
from genejax.runtime.materialization import (
    ProcessLocalStageDiagnostics,
    assert_process_local_distribution,
    process_local_stage_diagnostics,
)
from genejax.state import DynamicState, FieldState
from genejax.timestep.process_local_slicing import (
    _accumulated_update_distribution_kernel,
    _axis_sizes_from_model,
    _broadcast_field_outputs,
    _field_guess_for_source_solve,
    _fields_for_local_axis,
    _local_kinetic_static_arrays,
    _local_owned_derivatives,
    _local_phi_guess_or_none,
    _local_source_arrays,
    _owned_phi_derivative,
    _owned_vp_derivative,
    _process_local_runtime_context_for_state,
    _process_local_total_rhs,
    _reduce_or_gather_maxwell_sources,
    _reduce_or_gather_ohm_sources,
    _slice_array_for_axis_key,
    _slice_axis,
    _slice_nested_arrays_for_axis,
    _slice_phi_field,
    _stage_update_distribution_kernel,
    _state_update,
    _state_update_distribution,
    _state_update_distribution_kernel,
    _state_with_local_fields,
    _total_rhs_distribution,
    _total_rhs_distribution_kernel,
    _total_rhs_with_production_dynamic,
    _total_rhs_with_production_dynamic_kernel,
    _with_epar_field,
)
from genejax.timestep.process_local_slicing import (
    _production_phi_halo_inputs as _slicing_phi_halo_inputs,
)
from genejax.timestep.schedule import run_rk4_schedule
from genejax.timestep.stage import (
    KineticFieldStageDiagnostics,
    stage_communication_plan,
)
from genejax.timestep.stage_inputs import (
    StageInputOverlays,
    build_kinetic_field_stage_inputs,
)


def _production_phi_halo_inputs(inputs, *, context, process_count):
    return _slicing_phi_halo_inputs(
        inputs,
        context=context,
        process_count=process_count,
        halo_fn=jax_process_halo_axis_array,
    )


@dataclass(frozen=True)
class _ProcessLocalStageOutputs:
    derivative: Any
    fields: Any
    diagnostics: KineticFieldStageDiagnostics


def step_process_local_case(
    plan: RuntimePlan,
    state: DynamicState,
    *,
    global_step: Callable[[RuntimePlan, DynamicState], StepResult],
) -> StepResult:
    """Advance one process-local shard through the distributed field-solve path."""

    static_model = plan.static_model
    axis = plan.execution.axis
    process_count = plan.execution.parts
    field_distribution = static_model.policies["field"].get("field_solve_distribution", "owner_broadcast")
    context = _process_local_runtime_context_for_state(static_model, axis=axis, state=state)
    assert_process_local_distribution(state, context=context)
    if process_count == 1:
        result = global_step(plan, state)
        return result._replace(
            stage_diagnostics=(
                *tuple(result.stage_diagnostics),
                {
                    "process_local": dict(
                        process_local_stage_diagnostics(
                            process_count=1,
                            field_solve_distribution=field_distribution,
                        ).metadata()
                    )
                },
            ),
        )
    if field_distribution == "source_reduce":
        return step_process_local_source_reduce_case(plan, state, axis=axis, process_count=process_count)
    raise ValueError("process-local distributed runtime requires field_solve_distribution='source_reduce'")


def step_process_local_source_reduce_case(
    plan: RuntimePlan,
    state: DynamicState,
    *,
    axis: str,
    process_count: int,
    rk4_startup: bool = False,
) -> StepResult:
    """Advance one process-local shard using source-reduced field inputs."""

    if plan.time_stepping_scheme == "ferk4" and not rk4_startup:
        return plan.stepper.step(plan, state)

    static_model = plan.static_model
    context = _process_local_runtime_context_for_state(static_model, axis=axis, state=state)
    assert_process_local_distribution(state, context=context)

    def solve(stage_state, guess):
        return solve_process_local_maxwell_fields_for_state(
            plan,
            stage_state,
            axis=axis,
            context=context,
            process_count=process_count,
            initial_guess=guess,
        )

    def evaluate(distribution, time, index, guess):
        maxwell_outputs = None
        if axis == "phi" and plan.resources is not None and plan.resources.ohm_solver is not None:
            stage_state = replace(state, distribution=distribution, time=time)
            maxwell_outputs = _solve_process_local_maxwell_outputs(
                plan,
                stage_state,
                axis=axis,
                context=context,
                process_count=process_count,
                initial_guess=guess,
            )
            if index != 1:
                stage_state = replace(
                    stage_state,
                    fields=FieldState(
                        phi=maxwell_outputs.phi,
                        apar=maxwell_outputs.apar,
                        bpar=maxwell_outputs.bpar,
                        epar=guess.epar,
                    ),
                )
        else:
            stage_state = (
                state
                if index == 1
                else solve(replace(state, distribution=distribution, time=time), guess)
            )
        outputs = evaluate_process_local_source_reduce_stage(
            plan,
            stage_state,
            axis=axis,
            context=context,
            process_count=process_count,
            stage_time=time,
            stage_index=index,
            field_guess=guess,
            maxwell_outputs=maxwell_outputs,
        )
        return outputs.derivative, field_initial_guess_from_outputs(outputs.fields), outputs.diagnostics

    def update(distribution, derivative, scale, index, kind):
        kernel = (
            _stage_update_distribution_kernel
            if kind == "stage"
            else (_state_update_distribution_kernel if index == 1 else _accumulated_update_distribution_kernel)
        )
        result = kernel(distribution, derivative, jnp.asarray(scale, dtype=jnp.float64))
        if kind == "accumulate":
            jax.block_until_ready(result)
        return result

    result = run_rk4_schedule(
        state,
        plan.dt,
        initial_guess=field_initial_guess_from_state(
            _state_with_local_fields(state, axis=axis, context=context)
        ),
        evaluate=evaluate,
        update=update,
        finish=solve,
    )
    diagnostics = process_local_stage_diagnostics(
        process_count=process_count,
        field_solve_distribution="source_reduce",
    )
    if axis == "phi":
        static_arrays = static_model.kinetic_static_arrays.get("static", {})
        exchanges_per_stage = (
            2
            if static_arrays.get("production_static_rhs")
            else int(static_model.plans["static_vlasov"].include_phi_advection)
        )
        diagnostics = ProcessLocalStageDiagnostics(
            halo_exchange_count=4 * exchanges_per_stage,
            local_rhs_term_count=4,
        )
    return result._replace(
        stage_diagnostics=(*result.stage_diagnostics, {"process_local": dict(diagnostics.metadata())})
    )


def evaluate_process_local_source_reduce_stage(
    plan: RuntimePlan,
    stage_state: DynamicState,
    *,
    axis: str,
    context,
    process_count: int,
    stage_time: float,
    stage_index: int,
    field_guess,
    maxwell_outputs: FieldSolveOutputs | None = None,
    solve_ohm: bool = True,
) -> _ProcessLocalStageOutputs:
    """Evaluate one local-shaped RK stage with source-reduced field inputs."""

    static_model = plan.static_model
    stage_state = _state_with_local_fields(stage_state, axis=axis, context=context)
    local_kinetic_arrays = _local_kinetic_static_arrays(static_model, context=context, axis=axis)
    collision = dict(local_kinetic_arrays["collision"])
    collision["collision_target"] = jnp.asarray(stage_state.distribution, dtype=jnp.float64)
    if plan.cached_collision_logarithm is not None:
        collision["collision_collog"] = plan.cached_collision_logarithm
    local_kinetic_arrays = {**local_kinetic_arrays, "collision": collision}
    local_static_model = replace(
        static_model,
        kinetic_static_arrays=local_kinetic_arrays,
        ohm_arrays=_local_source_arrays(static_model.ohm_arrays, context=context, axis=axis),
    )
    inputs = build_kinetic_field_stage_inputs(
        StageContext(
            static_model=local_static_model,
            state=stage_state,
            stage_time=stage_time,
            stage_index=stage_index,
        ),
        overlays=StageInputOverlays(static_arrays={"collision": collision}),
    )
    if axis == "phi" and inputs.static_inputs.static_arrays.get("production_static_rhs"):
        inputs = _production_phi_halo_inputs(inputs, context=context, process_count=process_count)
    dfdvp, dfdphi = _local_owned_derivatives(
        stage_state, static_model, axis=axis, context=context, process_count=process_count
    )
    pre_dynamic = build_pre_dynamic_kinetic_rhs(
        inputs.static_inputs,
        inputs.collision_inputs,
        static_plan=static_model.plans["static_vlasov"],
        collision_plan=static_model.plans["collision"],
        dfdvp=dfdvp,
        dfdphi=dfdphi,
    )
    if not solve_ohm:
        derivative, dynamic_diagnostics = _process_local_total_rhs(
            pre_dynamic.pre_dynamic,
            inputs.induction_inputs.distribution,
            stage_state.fields.epar,
            inputs.induction_inputs.static_arrays,
            induction_plan=static_model.plans["induction"],
            rhs_kernel=plan.resources.induction_rhs_kernel,
        )
        return _ProcessLocalStageOutputs(
            derivative=derivative,
            fields=stage_state.fields,
            diagnostics=KineticFieldStageDiagnostics(
                pre_dynamic=pre_dynamic.diagnostics,
                field_solve=None,
                dynamic=dynamic_diagnostics,
                full=None,
                communication_plan=stage_communication_plan(inputs),
            ),
        )
    local_field_inputs = (
        None
        if maxwell_outputs is not None
        else _process_local_maxwell_source(plan, inputs.distribution, axis=axis, context=context)
    )
    local_ohm_arrays = _local_source_arrays(static_model.ohm_arrays, context=context, axis=axis)
    pre_dynamic_rhs = pre_dynamic.pre_dynamic
    pre_dynamic_diagnostics = pre_dynamic.diagnostics
    pre_dynamic = None
    if axis == "phi" and plan.resources is not None and plan.resources.ohm_input_runner is not None:
        local_ohm_inputs = plan.resources.ohm_input_runner(inputs.distribution, pre_dynamic_rhs)
    elif dfdvp is not None:
        local_ohm_inputs = build_ohm_inputs_from_dfdvp(pre_dynamic_rhs, dfdvp, local_ohm_arrays)
    else:
        local_ohm_inputs = compute_local_ohm_source(inputs.distribution, pre_dynamic_rhs, local_ohm_arrays)
    field_inputs = (
        None
        if maxwell_outputs is not None
        else _reduce_or_gather_maxwell_sources(local_field_inputs, axis=axis, process_count=process_count)
    )
    local_field_inputs = None
    ohm_inputs = _reduce_or_gather_ohm_sources(local_ohm_inputs, axis=axis, process_count=process_count)
    local_ohm_inputs = None
    if maxwell_outputs is not None:
        if axis != "phi" or plan.resources is None or plan.resources.ohm_solver is None:
            raise ValueError("reusing Maxwell outputs requires a local phi Ohm solver")
        guess = _field_guess_for_source_solve(field_guess, axis=axis, context=context)
        epar, ohm_diagnostics = plan.resources.ohm_solver(ohm_inputs, initial_guess=guess.epar)
        fields = replace(
            maxwell_outputs,
            epar=epar,
            diagnostics=replace(
                maxwell_outputs.diagnostics,
                ohm=ohm_diagnostics,
                placement=inputs.field_solver_placement,
            ),
        )
    else:
        fields = (plan.resources.field_solver if plan.resources else field_solver_for_model(static_model))(
            field_inputs,
            static_model.field_static,
            static_model.field_caches,
            ohm_inputs=ohm_inputs,
            policy=inputs.field_policy,
            initial_guess=_field_guess_for_source_solve(field_guess, axis=axis, context=context),
            placement=inputs.field_solver_placement,
        )
    field_inputs = ohm_inputs = None
    if axis == "phi":
        local_fields = fields
    else:
        fields = _broadcast_field_outputs(fields, process_count=process_count)
        local_fields = _fields_for_local_axis(fields, axis=axis, context=context)
    field_diagnostics = fields.diagnostics
    fields = None
    try:
        jax.block_until_ready(local_fields.epar)
    except Exception:
        print(f"[process-local] failed blocking epar after field solve at RK stage {stage_index}", flush=True)
        raise
    derivative, dynamic_diagnostics = _process_local_total_rhs(
        pre_dynamic_rhs,
        inputs.induction_inputs.distribution,
        local_fields.epar,
        inputs.induction_inputs.static_arrays,
        induction_plan=static_model.plans["induction"],
        rhs_kernel=plan.resources.induction_rhs_kernel if axis == "phi" and plan.resources is not None else None,
    )
    pre_dynamic_rhs = None
    try:
        jax.block_until_ready(derivative)
    except Exception:
        print(f"[process-local] failed blocking derivative after RK stage {stage_index}", flush=True)
        raise
    diagnostics = KineticFieldStageDiagnostics(
        pre_dynamic=pre_dynamic_diagnostics,
        field_solve=field_diagnostics,
        dynamic=dynamic_diagnostics,
        full=None,
        communication_plan=stage_communication_plan(inputs),
    )
    return _ProcessLocalStageOutputs(derivative=derivative, fields=local_fields, diagnostics=diagnostics)


def solve_process_local_maxwell_fields_for_state(
    plan: RuntimePlan,
    state: DynamicState,
    *,
    axis: str,
    context,
    process_count: int,
    initial_guess,
) -> DynamicState:
    """Solve Maxwell fields for a local shard using reduced field sources."""

    fields = _solve_process_local_maxwell_outputs(
        plan, state, axis=axis, context=context, process_count=process_count, initial_guess=initial_guess
    )
    if axis == "phi":
        local_fields = fields
    else:
        fields = _broadcast_field_outputs(fields, process_count=process_count)
        local_fields = _fields_for_local_axis(fields, axis=axis, context=context)
    has_epar = fields.epar is not None
    fields = None
    return replace(
        state,
        fields=FieldState(
            phi=local_fields.phi,
            apar=local_fields.apar,
            bpar=local_fields.bpar,
            epar=local_fields.epar if has_epar else state.fields.epar,
        ),
    )


def _process_local_maxwell_source(plan, distribution, *, axis, context):
    if axis == "phi" and plan.resources is not None and plan.resources.maxwell_input_kernel is not None:
        return MaxwellFieldInputs(*plan.resources.maxwell_input_kernel(distribution))
    return compute_local_maxwell_source(
        distribution,
        _local_source_arrays(plan.static_model.field_inputs_static, context=context, axis=axis),
    )


def _solve_process_local_maxwell_outputs(
    plan, state, *, axis, context, process_count, initial_guess
) -> FieldSolveOutputs:
    """Build and solve one Maxwell source, retaining outputs for the RK stage."""
    static_model = plan.static_model
    local_field_inputs = _process_local_maxwell_source(
        plan, state.distribution, axis=axis, context=context
    )
    field_inputs = _reduce_or_gather_maxwell_sources(
        local_field_inputs, axis=axis, process_count=process_count
    )
    local_field_inputs = None
    return (plan.resources.field_solver if plan.resources else field_solver_for_model(static_model))(
        field_inputs,
        static_model.field_static,
        static_model.field_caches,
        initial_guess=_field_guess_for_source_solve(initial_guess, axis=axis, context=context),
    )


__all__ = [
    "_ProcessLocalStageOutputs",
    "_accumulated_update_distribution_kernel",
    "_axis_sizes_from_model",
    "_broadcast_field_outputs",
    "_field_guess_for_source_solve",
    "_fields_for_local_axis",
    "_local_kinetic_static_arrays",
    "_local_owned_derivatives",
    "_local_phi_guess_or_none",
    "_local_source_arrays",
    "_owned_phi_derivative",
    "_owned_vp_derivative",
    "_process_local_maxwell_source",
    "_process_local_runtime_context_for_state",
    "_process_local_total_rhs",
    "_production_phi_halo_inputs",
    "_reduce_or_gather_maxwell_sources",
    "_reduce_or_gather_ohm_sources",
    "_slice_array_for_axis_key",
    "_slice_axis",
    "_slice_nested_arrays_for_axis",
    "_slice_phi_field",
    "_solve_process_local_maxwell_outputs",
    "_stage_update_distribution_kernel",
    "_state_update",
    "_state_update_distribution",
    "_state_update_distribution_kernel",
    "_state_with_local_fields",
    "_total_rhs_distribution",
    "_total_rhs_distribution_kernel",
    "_total_rhs_with_production_dynamic",
    "_total_rhs_with_production_dynamic_kernel",
    "_with_epar_field",
    "evaluate_process_local_source_reduce_stage",
    "solve_process_local_maxwell_fields_for_state",
    "step_process_local_case",
    "step_process_local_source_reduce_case",
]
