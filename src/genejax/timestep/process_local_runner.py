"""Process-local timestep runners for distributed direct runtime paths."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp

from genejax.backend import (
    jax_broadcast_from_primary,
    jax_process_halo_axis_array,
    jax_process_reduce_sum,
)
from genejax.field_solver.distributed import (
    compute_local_maxwell_source,
    compute_local_ohm_source,
    reduce_maxwell_sources,
    reduce_ohm_sources,
    slice_field_source_arrays_for_layout,
)
from genejax.field_solver.inputs import MaxwellFieldInputs
from genejax.field_solver.ohm import build_ohm_inputs_from_dfdvp
from genejax.field_solver.runtime import (
    field_initial_guess_from_outputs,
    field_initial_guess_from_state,
    field_solver_for_model,
)
from genejax.field_solver.stage import FieldInitialGuess, FieldSolveOutputs
from genejax.kinetic import (
    build_dynamic_kinetic_rhs,
    build_pre_dynamic_kinetic_rhs,
)
from genejax.kinetic.terms.induction.contract import InductionDiagnostics
from genejax.kinetic.terms.induction.epar import accumulate_dynamic_induction
from genejax.kinetic.types import KineticDynamicDiagnostics, KineticTermInputs
from genejax.math_ops.stencils import (
    centered_periodic_derivative_4th,
    centered_vp_derivative_4th,
)
from genejax.model import StageContext, StaticModel
from genejax.numerics.time_integration import StepResult
from genejax.runtime import RuntimePlan
from genejax.runtime.materialization import (
    ProcessLocalStageDiagnostics,
    assert_process_local_distribution,
    process_local_stage_diagnostics,
)
from genejax.sharding import combine_requirements, requires_halo
from genejax.state import DynamicState, FieldState
from genejax.timestep.schedule import run_rk4_schedule
from genejax.timestep.stage import (
    KineticFieldStageDiagnostics,
    stage_communication_plan,
)
from genejax.timestep.stage_inputs import (
    StageInputOverlays,
    build_kinetic_field_stage_inputs,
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
            plan, stage_state, axis=axis, context=context,
            process_count=process_count, initial_guess=guess,
        )

    def evaluate(distribution, time, index, guess):
        maxwell_outputs = None
        if axis == "phi" and plan.resources is not None and plan.resources.ohm_solver is not None:
            # Match the sectioned runner: one Maxwell solve before the kinetic
            # RHS, followed by an Ohm-only solve using that RHS.
            stage_state = replace(state, distribution=distribution, time=time)
            maxwell_outputs = _solve_process_local_maxwell_outputs(
                plan, stage_state, axis=axis, context=context,
                process_count=process_count, initial_guess=guess,
            )
            if index != 1:
                stage_state = replace(stage_state, fields=FieldState(
                    phi=maxwell_outputs.phi, apar=maxwell_outputs.apar,
                    bpar=maxwell_outputs.bpar, epar=guess.epar,
                ))
        else:
            stage_state = state if index == 1 else solve(
                replace(state, distribution=distribution, time=time), guess,
            )
        outputs = evaluate_process_local_source_reduce_stage(
            plan, stage_state, axis=axis, context=context, process_count=process_count,
            stage_time=time, stage_index=index, field_guess=guess,
            maxwell_outputs=maxwell_outputs,
        )
        return outputs.derivative, field_initial_guess_from_outputs(outputs.fields), outputs.diagnostics

    def update(distribution, derivative, scale, index, kind):
        kernel = _stage_update_distribution_kernel if kind == 'stage' else (
            _state_update_distribution_kernel if index == 1 else _accumulated_update_distribution_kernel
        )
        result = kernel(distribution, derivative, jnp.asarray(scale, dtype=jnp.float64))
        if kind == 'accumulate':
            jax.block_until_ready(result)
        return result

    result = run_rk4_schedule(
        state, plan.dt,
        initial_guess=field_initial_guess_from_state(_state_with_local_fields(state, axis=axis, context=context)),
        evaluate=evaluate, update=update, finish=solve,
    )
    diagnostics = process_local_stage_diagnostics(
        process_count=process_count, field_solve_distribution="source_reduce",
    )
    if axis == "phi":
        static_arrays = static_model.kinetic_static_arrays.get("static", {})
        exchanges_per_stage = 2 if static_arrays.get("production_static_rhs") else int(
            static_model.plans["static_vlasov"].include_phi_advection
        )
        diagnostics = ProcessLocalStageDiagnostics(
            halo_exchange_count=4 * exchanges_per_stage, local_rhs_term_count=4,
        )
    return result._replace(stage_diagnostics=(
        *result.stage_diagnostics, {"process_local": dict(diagnostics.metadata())},
    ))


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
        stage_state,
        static_model,
        axis=axis,
        context=context,
        process_count=process_count,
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
            pre_dynamic.pre_dynamic, inputs.induction_inputs.distribution,
            stage_state.fields.epar, inputs.induction_inputs.static_arrays,
            induction_plan=static_model.plans["induction"],
            rhs_kernel=plan.resources.induction_rhs_kernel,
        )
        return _ProcessLocalStageOutputs(
            derivative=derivative, fields=stage_state.fields,
            diagnostics=KineticFieldStageDiagnostics(
                pre_dynamic=pre_dynamic.diagnostics, field_solve=None,
                dynamic=dynamic_diagnostics, full=None,
                communication_plan=stage_communication_plan(inputs),
            ),
        )
    local_field_inputs = None if maxwell_outputs is not None else _process_local_maxwell_source(
        plan, inputs.distribution, axis=axis, context=context,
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
    field_inputs = None if maxwell_outputs is not None else _reduce_or_gather_maxwell_sources(
        local_field_inputs,
        axis=axis,
        process_count=process_count,
    )
    local_field_inputs = None
    ohm_inputs = _reduce_or_gather_ohm_sources(
        local_ohm_inputs,
        axis=axis,
        process_count=process_count,
    )
    local_ohm_inputs = None
    if maxwell_outputs is not None:
        if axis != "phi" or plan.resources is None or plan.resources.ohm_solver is None:
            raise ValueError("reusing Maxwell outputs requires a local phi Ohm solver")
        guess = _field_guess_for_source_solve(field_guess, axis=axis, context=context)
        epar, ohm_diagnostics = plan.resources.ohm_solver(ohm_inputs, initial_guess=guess.epar)
        fields = replace(
            maxwell_outputs, epar=epar,
            diagnostics=replace(
                maxwell_outputs.diagnostics, ohm=ohm_diagnostics,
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
    field_inputs = None
    ohm_inputs = None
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
    pre_dynamic_diagnostics = None
    dynamic_diagnostics = None
    inputs = None
    stage_state = None
    local_static_model = None
    local_kinetic_arrays = None
    collision = None
    local_ohm_arrays = None
    return _ProcessLocalStageOutputs(
        derivative=derivative,
        fields=local_fields,
        diagnostics=diagnostics,
    )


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
        plan, state, axis=axis, context=context,
        process_count=process_count, initial_guess=initial_guess,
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
    plan, state, *, axis, context, process_count, initial_guess,
) -> FieldSolveOutputs:
    """Build and solve one Maxwell source, retaining outputs for the RK stage."""
    static_model = plan.static_model
    local_field_inputs = _process_local_maxwell_source(
        plan, state.distribution, axis=axis, context=context,
    )
    field_inputs = _reduce_or_gather_maxwell_sources(
        local_field_inputs,
        axis=axis,
        process_count=process_count,
    )
    local_field_inputs = None
    fields = (plan.resources.field_solver if plan.resources else field_solver_for_model(static_model))(
        field_inputs,
        static_model.field_static,
        static_model.field_caches,
        initial_guess=_field_guess_for_source_solve(initial_guess, axis=axis, context=context),
    )
    return fields


def _process_local_runtime_context_for_state(static_model: StaticModel, *, axis: str, state: DynamicState):
    from genejax.runtime.materialization import process_local_context

    return process_local_context(
        _axis_sizes_from_model(static_model),
        axis=axis,
        process_index=state.sharding_layout.process_index,
        process_count=state.sharding_layout.process_count,
        primary_writer=state.sharding_layout.process_index == 0,
    )


def _axis_sizes_from_model(static_model: StaticModel) -> dict[str, int]:
    return {
        "phi": int(static_model.mesh["n_phi"]),
        "species": len(static_model.species),
        "mesh": int(static_model.mesh["n_mesh"]),
        "v_parallel": int(static_model.velocity_grid.vp.size),
        "mu": int(static_model.velocity_grid.mu.size),
    }


def _reduce_or_gather_maxwell_sources(local_source, *, axis: str, process_count: int):
    if axis == "phi":
        return local_source
    return reduce_maxwell_sources(
        local_source,
        reducer=lambda value: jax_process_reduce_sum(value, process_count=process_count),
    )


def _reduce_or_gather_ohm_sources(local_source, *, axis: str, process_count: int):
    if axis == "phi":
        return local_source
    return reduce_ohm_sources(
        local_source,
        reducer=lambda value: jax_process_reduce_sum(value, process_count=process_count),
    )


def _broadcast_field_outputs(fields, *, process_count: int):
    return replace(
        fields,
        phi=jax_broadcast_from_primary(fields.phi, process_count=process_count),
        apar=jax_broadcast_from_primary(fields.apar, process_count=process_count),
        bpar=jax_broadcast_from_primary(fields.bpar, process_count=process_count),
        epar=None if fields.epar is None else jax_broadcast_from_primary(fields.epar, process_count=process_count),
    )


def _state_with_local_fields(state: DynamicState, *, axis: str, context) -> DynamicState:
    return replace(state, fields=_fields_for_local_axis(state.fields, axis=axis, context=context))


def _fields_for_local_axis(fields, *, axis: str, context) -> FieldState:
    if axis != "phi":
        return fields
    partition = context.local_layout.axis(axis)
    return FieldState(
        phi=_slice_phi_field(fields.phi, partition.local_start, partition.local_end),
        apar=_slice_phi_field(fields.apar, partition.local_start, partition.local_end),
        bpar=_slice_phi_field(fields.bpar, partition.local_start, partition.local_end),
        epar=_slice_phi_field(fields.epar, partition.local_start, partition.local_end),
    )


def _slice_phi_field(value, start: int, end: int):
    if value is None:
        return None
    array = jnp.asarray(value, dtype=jnp.float64)
    local_size = int(end) - int(start)
    if int(array.shape[0]) == local_size:
        return array
    return array[start:end]


def _production_phi_halo_inputs(inputs, *, context, process_count):
    """Exchange production stencil inputs; collision and moments remain owned."""
    width = 2

    def halo(value):
        return jax_process_halo_axis_array(
            value, axis_index=0, process_index=context.process_index,
            process_count=process_count, width=width, boundary="periodic",
        )

    static = inputs.static_inputs
    distribution = halo(static.distribution)
    # Nonlinear polarization derives h2 from these phi halos in the kernel.
    names = ("phi", "apar", "bpar")
    field_halos = halo(jnp.stack([static.fields[name] for name in names], axis=-1))
    fields = {**static.fields, **{name: field_halos[..., i] for i, name in enumerate(names)}}
    arrays = {**static.static_arrays, "owned_phi_range": (width, static.distribution.shape[0])}
    return replace(
        inputs,
        static_inputs=replace(static, distribution=distribution, fields=fields, static_arrays=arrays),
        communication_plan=combine_requirements(inputs.communication_plan, requires_halo("phi", width, boundary="periodic")),
    )


def _local_owned_derivatives(
    state: DynamicState,
    static_model: StaticModel,
    *,
    axis: str,
    context,
    process_count: int,
):
    if axis == "v_parallel":
        return (
            _owned_vp_derivative(state.distribution, static_model, context=context, process_count=process_count),
            None,
        )
    static_plan = static_model.plans["static_vlasov"]
    if axis == "phi" and static_plan.include_phi_advection:
        return (
            None,
            _owned_phi_derivative(state.distribution, static_model, context=context, process_count=process_count),
        )
    return None, None


def _owned_vp_derivative(distribution, static_model: StaticModel, *, context, process_count: int):
    width = 2
    halo = jax_process_halo_axis_array(
        distribution,
        axis_index=3,
        process_index=context.process_index,
        process_count=process_count,
        width=width,
        boundary="none",
    )
    derivative = centered_vp_derivative_4th(
        halo,
        jnp.asarray(static_model.velocity_grid.vp, dtype=jnp.float64),
    )
    partition = context.local_layout.axis("v_parallel")
    return _slice_axis(
        derivative,
        axis_index=3,
        start=width,
        end=width + int(partition.local_end - partition.local_start),
    )


def _owned_phi_derivative(distribution, static_model: StaticModel, *, context, process_count: int):
    width = 2
    halo = jax_process_halo_axis_array(
        distribution,
        axis_index=0,
        process_index=context.process_index,
        process_count=process_count,
        width=width,
        boundary="periodic",
    )
    static_arrays = static_model.kinetic_static_arrays.get("static", static_model.kinetic_static_arrays)
    derivative = centered_periodic_derivative_4th(
        halo,
        static_arrays["dphi"],
        axis=0,
    )
    partition = context.local_layout.axis("phi")
    return _slice_axis(
        derivative,
        axis_index=0,
        start=width,
        end=width + int(partition.local_end - partition.local_start),
    )


def _slice_axis(array, *, axis_index: int, start: int, end: int):
    selectors = [slice(None)] * array.ndim
    selectors[int(axis_index)] = slice(int(start), int(end))
    return array[tuple(selectors)]


def _field_guess_for_source_solve(initial_guess, *, axis: str, context):
    if initial_guess is None or axis != "phi":
        return initial_guess
    return FieldInitialGuess(
        phi=_local_phi_guess_or_none(initial_guess.phi, context=context),
        apar=_local_phi_guess_or_none(initial_guess.apar, context=context),
        epar=_local_phi_guess_or_none(initial_guess.epar, context=context),
    )


def _local_phi_guess_or_none(value, *, context):
    if value is None:
        return None
    partition = context.local_layout.axis("phi")
    local_size = int(partition.local_end - partition.local_start)
    if int(value.shape[0]) == local_size:
        return value
    if int(value.shape[0]) == int(partition.global_size):
        return value[int(partition.local_start) : int(partition.local_end)]
    return None


def _local_kinetic_static_arrays(static_model: StaticModel, *, context, axis: str) -> dict[str, Any]:
    if axis == "phi":
        # Production geometry, map rows, species parameters and velocity grids
        # are plane-independent. Never infer a phi axis from their lengths.
        partition = context.local_layout.axis(axis)
        phi_coefficients = {
            "vp_advection", "phi_advection", "epar_coefficient",
            "collision_target", "collision_frequency", "collision_collog",
        }

        def local(key, value):
            has_phi_axis = hasattr(value, "ndim") and (
                value.ndim == 5 or (key in phi_coefficients and value.ndim >= 2)
            )
            if has_phi_axis and value.shape[0] == partition.global_size:
                return value[partition.local_start:partition.local_end]
            return value
        return {
            name: {key: local(key, value) for key, value in arrays.items()}
            for name, arrays in static_model.kinetic_static_arrays.items()
        }
    return {
        name: _slice_nested_arrays_for_axis(arrays, context=context, axis=axis)
        for name, arrays in static_model.kinetic_static_arrays.items()
    }


def _local_source_arrays(arrays, *, context, axis: str):
    return slice_field_source_arrays_for_layout(arrays, context.local_layout, axis=axis)


def _slice_nested_arrays_for_axis(value, *, context, axis: str):
    if isinstance(value, dict):
        return {key: _slice_nested_arrays_for_axis(item, context=context, axis=axis) for key, item in value.items()}
    return _slice_array_for_axis_key(value, key=None, context=context, axis=axis)


def _slice_array_for_axis_key(value, *, key: str | None, context, axis: str):
    # Keep non-array scalars/callables untouched. Field-source builders perform
    # key-aware slicing for source arrays; this helper handles kinetic arrays
    # that need the same local velocity/species lengths as the shard.
    if not hasattr(value, "shape"):
        return value
    array = jnp.asarray(value)
    partition = context.local_layout.axis(axis)
    start = int(partition.local_start)
    end = int(partition.local_end)
    if axis == "phi" and array.ndim >= 1 and array.shape[0] == context.local_layout.axis(axis).global_size:
        return array[start:end, ...]
    if axis == "v_parallel" and array.ndim == 1 and array.shape[0] == context.local_layout.axis(axis).global_size:
        return array[start:end]
    if axis == "mu" and array.ndim == 1 and array.shape[0] == context.local_layout.axis(axis).global_size:
        return array[start:end]
    if axis == "species" and array.ndim >= 1 and array.shape[0] == context.local_layout.axis(axis).global_size:
        return array[start:end, ...]
    return value


def _with_epar_field(induction_inputs, epar):
    fields = dict(induction_inputs.fields)
    fields["epar"] = epar
    return replace(induction_inputs, fields=fields)


def _process_local_total_rhs(pre_dynamic_rhs, distribution, epar, induction_arrays, *, induction_plan, rhs_kernel=None):
    if rhs_kernel is not None:
        derivative = rhs_kernel(pre_dynamic_rhs, distribution, epar)
        diagnostics = KineticDynamicDiagnostics(induction=InductionDiagnostics(
            subterms=induction_plan.subterms,
            math_ops=("production_dynamic_induction_kernel",) if induction_arrays.get("production_dynamic_rhs") else (),
            field_name=induction_plan.field_name,
            coefficient_name=induction_plan.coefficient_name,
        ))
        return derivative, diagnostics
    if induction_arrays.get("production_dynamic_rhs") and distribution.ndim == 5 and epar is not None and epar.ndim == 2:
        derivative = _total_rhs_with_production_dynamic_kernel(
            pre_dynamic_rhs,
            distribution,
            epar,
            induction_arrays["dynamic_arrays"],
        )
        diagnostics = KineticDynamicDiagnostics(
            induction=InductionDiagnostics(
                subterms=induction_plan.subterms,
                math_ops=("production_dynamic_induction_kernel",),
                field_name=induction_plan.field_name,
                coefficient_name=induction_plan.coefficient_name,
            )
        )
        return derivative, diagnostics

    dynamic = build_dynamic_kinetic_rhs(
        KineticTermInputs(
            distribution=distribution,
            fields={"epar": epar},
            static_arrays=induction_arrays,
        ),
        induction_plan=induction_plan,
    )
    return _total_rhs_distribution_kernel(pre_dynamic_rhs, dynamic.dynamic), dynamic.diagnostics


def _state_update_distribution(distribution, derivative, scale):
    return (
        jnp.asarray(distribution, dtype=jnp.float64)
        + jnp.asarray(scale, dtype=jnp.float64) * jnp.asarray(derivative, dtype=jnp.float64)
    )


def _total_rhs_distribution(pre_dynamic_rhs, dynamic_rhs):
    return pre_dynamic_rhs + dynamic_rhs


def _total_rhs_with_production_dynamic(pre_dynamic_rhs, distribution, epar, arrays):
    return accumulate_dynamic_induction(pre_dynamic_rhs, distribution, epar, arrays)


_total_rhs_with_production_dynamic_kernel = jax.jit(_total_rhs_with_production_dynamic, donate_argnums=(0,))
_total_rhs_distribution_kernel = jax.jit(_total_rhs_distribution, donate_argnums=(0,))
_state_update_distribution_kernel = jax.jit(_state_update_distribution)
_stage_update_distribution_kernel = jax.jit(_state_update_distribution, donate_argnums=(1,))
_accumulated_update_distribution_kernel = jax.jit(_state_update_distribution, donate_argnums=(0,))


def _state_update(state: DynamicState, derivative, scale: float, time: float) -> DynamicState:
    return replace(
        state,
        time=float(time),
        distribution=_state_update_distribution_kernel(
            state.distribution,
            derivative,
            jnp.asarray(scale, dtype=jnp.float64),
        ),
    )
