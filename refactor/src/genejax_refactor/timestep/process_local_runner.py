"""Process-local timestep runners for distributed direct runtime paths."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import jax
import jax.numpy as jnp

from genejax_refactor.backend import (
    jax_broadcast_from_primary,
    jax_process_all_gather_axis_array,
    jax_process_halo_axis_array,
    jax_process_reduce_sum,
)
from genejax_refactor.field_solver.distributed import (
    compute_local_maxwell_source,
    compute_local_ohm_source,
    reduce_maxwell_sources,
    reduce_ohm_sources,
    slice_field_source_arrays_for_layout,
)
from genejax_refactor.field_solver.runtime import (
    field_initial_guess_from_outputs,
    field_initial_guess_from_state,
    field_solver_for_model,
)
from genejax_refactor.field_solver.stage import FieldInitialGuess
from genejax_refactor.field_solver.ohm import build_ohm_inputs_from_dfdvp
from genejax_refactor.kinetic import (
    build_dynamic_kinetic_rhs,
    build_pre_dynamic_kinetic_rhs,
)
from genejax_refactor.kinetic.terms.induction.contract import InductionDiagnostics
from genejax_refactor.kinetic.terms.induction.epar import CENTERED_4TH_OFFSETS, vp_shift_slices
from genejax_refactor.kinetic.types import KineticDynamicDiagnostics, KineticTermInputs
from genejax_refactor.math_ops.stencils import (
    centered_periodic_derivative_4th,
    centered_vp_derivative_4th,
)
from genejax_refactor.model import StageContext, StaticModel
from genejax_refactor.numerics.time_integration import CLASSICAL_RK4, StepResult
from genejax_refactor.runtime import RuntimePlan
from genejax_refactor.runtime.materialization import (
    assert_process_local_distribution,
    process_local_stage_diagnostics,
)
from genejax_refactor.state import DynamicState, FieldState
from genejax_refactor.timestep.stage import (
    KineticFieldStageDiagnostics,
    stage_communication_plan,
)
from genejax_refactor.timestep.stage_inputs import (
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
    axis = _metadata_value(plan.metadata, "runtime")
    process_count = int(_metadata_value(plan.metadata, "sharding_parts"))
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
) -> StepResult:
    """Advance one process-local shard using source-reduced field inputs."""

    static_model = plan.static_model
    context = _process_local_runtime_context_for_state(static_model, axis=axis, state=state)
    assert_process_local_distribution(state, context=context)
    accumulated_distribution = jnp.asarray(state.distribution, dtype=jnp.float64)
    previous_derivative = None
    previous_field_guess = field_initial_guess_from_state(_state_with_local_fields(state, axis=axis, context=context))
    stage_diagnostics = []

    for stage_index, (node, weight) in enumerate(
        zip(CLASSICAL_RK4.nodes, CLASSICAL_RK4.weights, strict=True),
        start=1,
    ):
        stage_time = float(state.time + node * plan.dt)
        stage_distribution = None
        if stage_index == 1:
            stage_state = state
        else:
            if previous_derivative is None:
                raise RuntimeError("RK previous stage derivative is missing")
            stage_distribution = _stage_update_distribution_kernel(
                state.distribution,
                previous_derivative,
                jnp.asarray(node * plan.dt, dtype=jnp.float64),
            )
            previous_derivative = None
            stage_state = replace(
                state,
                distribution=stage_distribution,
                time=float(stage_time),
            )
            stage_state = solve_process_local_maxwell_fields_for_state(
                plan,
                stage_state,
                axis=axis,
                context=context,
                process_count=process_count,
                initial_guess=previous_field_guess,
            )

        outputs = evaluate_process_local_source_reduce_stage(
            plan,
            stage_state,
            axis=axis,
            context=context,
            process_count=process_count,
            stage_time=stage_time,
            stage_index=stage_index,
            field_guess=previous_field_guess,
        )
        derivative = outputs.derivative
        diagnostics = outputs.diagnostics
        previous_field_guess = field_initial_guess_from_outputs(outputs.fields)
        outputs = None
        stage_state = None
        stage_distribution = None
        accumulated_update = (
            _state_update_distribution_kernel
            if stage_index == 1
            else _accumulated_update_distribution_kernel
        )
        accumulated_distribution = accumulated_update(
            accumulated_distribution,
            derivative,
            jnp.asarray(weight * plan.dt, dtype=jnp.float64),
        )
        try:
            jax.block_until_ready(accumulated_distribution)
        except Exception:
            print(f"[process-local] failed blocking accumulated distribution after RK stage {stage_index}", flush=True)
            raise
        previous_derivative = derivative
        derivative = None
        stage_diagnostics.append(diagnostics)

    next_state = replace(
        state,
        distribution=accumulated_distribution,
        time=float(state.time + plan.dt),
        step=int(state.step + 1),
        fields=replace(state.fields, epar=previous_field_guess.epar),
    )
    final_state = solve_process_local_maxwell_fields_for_state(
        plan,
        next_state,
        axis=axis,
        context=context,
        process_count=process_count,
        initial_guess=previous_field_guess,
    )
    diagnostics = process_local_stage_diagnostics(
        process_count=process_count,
        field_solve_distribution="source_reduce",
    )
    return StepResult(
        state=final_state,
        derivative=None,
        stage_diagnostics=(
            *tuple(stage_diagnostics),
            {"process_local": dict(diagnostics.metadata())},
        ),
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
    local_field_inputs = compute_local_maxwell_source(
        inputs.distribution,
        _local_source_arrays(static_model.field_inputs_static, context=context, axis=axis),
    )
    local_ohm_arrays = _local_source_arrays(static_model.ohm_arrays, context=context, axis=axis)
    pre_dynamic_rhs = pre_dynamic.pre_dynamic
    pre_dynamic_diagnostics = pre_dynamic.diagnostics
    pre_dynamic = None
    local_ohm_inputs = (
        build_ohm_inputs_from_dfdvp(pre_dynamic_rhs, dfdvp, local_ohm_arrays)
        if dfdvp is not None
        else compute_local_ohm_source(inputs.distribution, pre_dynamic_rhs, local_ohm_arrays)
    )
    field_inputs = _reduce_or_gather_maxwell_sources(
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
    fields = field_solver_for_model(static_model)(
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

    static_model = plan.static_model
    local_field_inputs = compute_local_maxwell_source(
        state.distribution,
        _local_source_arrays(static_model.field_inputs_static, context=context, axis=axis),
    )
    field_inputs = _reduce_or_gather_maxwell_sources(
        local_field_inputs,
        axis=axis,
        process_count=process_count,
    )
    local_field_inputs = None
    fields = field_solver_for_model(static_model)(
        field_inputs,
        static_model.field_static,
        static_model.field_caches,
        initial_guess=_field_guess_for_source_solve(initial_guess, axis=axis, context=context),
    )
    field_inputs = None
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


def _process_local_runtime_context_for_state(static_model: StaticModel, *, axis: str, state: DynamicState):
    from genejax_refactor.runtime.materialization import process_local_context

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


def _process_local_total_rhs(pre_dynamic_rhs, distribution, epar, induction_arrays, *, induction_plan):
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


def _metadata_value(metadata: tuple[tuple[str, Any], ...], key: str) -> Any:
    for name, value in metadata:
        if name == key:
            return value
    raise KeyError(key)


def _state_update_distribution(distribution, derivative, scale):
    return (
        jnp.asarray(distribution, dtype=jnp.float64)
        + jnp.asarray(scale, dtype=jnp.float64) * jnp.asarray(derivative, dtype=jnp.float64)
    )


def _total_rhs_distribution(pre_dynamic_rhs, dynamic_rhs):
    return pre_dynamic_rhs + dynamic_rhs


def _total_rhs_with_production_dynamic(pre_dynamic_rhs, distribution, epar, arrays):
    charge = arrays["charge"]
    mass = arrays["mass"]
    temp_scaling = arrays["temp_scaling"]
    is_compute = arrays["is_compute"]
    prefac_norm = charge / jnp.sqrt(2.0 * mass * temp_scaling)
    prefactor = (
        prefac_norm[None, :, None, None, None]
        * epar[:, None, :, None, None]
        * is_compute[None, None, :, None, None]
    )
    out = pre_dynamic_rhs
    inv_dv = 1.0 / (arrays["vp"][1] - arrays["vp"][0])
    for offset, coefficient in CENTERED_4TH_OFFSETS:
        target_v, source_v = vp_shift_slices(offset)
        out = out.at[:, :, :, target_v, :].add(
            coefficient * inv_dv * prefactor * distribution[:, :, :, source_v, :]
        )
    return out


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
