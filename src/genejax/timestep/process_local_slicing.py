"""Process-local axis slicing, halo exchange, source reduction, and state update helpers."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp

from genejax.backend import (
    jax_broadcast_from_primary,
    jax_process_halo_axis_array,
    jax_process_reduce_sum,
)
from genejax.field_solver.distributed import (
    reduce_maxwell_sources,
    reduce_ohm_sources,
    slice_field_source_arrays_for_layout,
)
from genejax.field_solver.stage import FieldInitialGuess
from genejax.kinetic import build_dynamic_kinetic_rhs
from genejax.kinetic.terms.induction.contract import InductionDiagnostics
from genejax.kinetic.terms.induction.epar import accumulate_dynamic_induction
from genejax.kinetic.types import KineticDynamicDiagnostics, KineticTermInputs
from genejax.math_ops.stencils import (
    centered_periodic_derivative_4th,
    centered_vp_derivative_4th,
)
from genejax.model import StaticModel
from genejax.sharding import combine_requirements, requires_halo
from genejax.state import DynamicState, FieldState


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


def _production_phi_halo_inputs(inputs, *, context, process_count, halo_fn=None):
    """Exchange production stencil inputs; collision and moments remain owned."""
    width = 2
    exchange_fn = jax_process_halo_axis_array if halo_fn is None else halo_fn

    def halo(value):
        return exchange_fn(
            value,
            axis_index=0,
            process_index=context.process_index,
            process_count=process_count,
            width=width,
            boundary="periodic",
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
        communication_plan=combine_requirements(
            inputs.communication_plan,
            requires_halo("phi", width, boundary="periodic"),
        ),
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
            "vp_advection",
            "phi_advection",
            "epar_coefficient",
            "collision_target",
            "collision_frequency",
            "collision_collog",
        }

        def local(key, value):
            has_phi_axis = hasattr(value, "ndim") and (
                value.ndim == 5 or (key in phi_coefficients and value.ndim >= 2)
            )
            if has_phi_axis and value.shape[0] == partition.global_size:
                return value[partition.local_start : partition.local_end]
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
        return {
            key: _slice_nested_arrays_for_axis(item, context=context, axis=axis)
            for key, item in value.items()
        }
    return _slice_array_for_axis_key(value, key=None, context=context, axis=axis)


def _slice_array_for_axis_key(value, *, key: str | None, context, axis: str):
    if not hasattr(value, "shape"):
        return value
    array = jnp.asarray(value)
    partition = context.local_layout.axis(axis)
    start = int(partition.local_start)
    end = int(partition.local_end)
    if axis == "phi" and array.ndim >= 1 and array.shape[0] == partition.global_size:
        return array[start:end, ...]
    if axis == "v_parallel" and array.ndim == 1 and array.shape[0] == partition.global_size:
        return array[start:end]
    if axis == "mu" and array.ndim == 1 and array.shape[0] == partition.global_size:
        return array[start:end]
    if axis == "species" and array.ndim >= 1 and array.shape[0] == partition.global_size:
        return array[start:end, ...]
    return value


def _with_epar_field(induction_inputs, epar):
    fields = dict(induction_inputs.fields)
    fields["epar"] = epar
    return replace(induction_inputs, fields=fields)


def _process_local_total_rhs(
    pre_dynamic_rhs,
    distribution,
    epar,
    induction_arrays,
    *,
    induction_plan,
    rhs_kernel=None,
):
    if rhs_kernel is not None:
        derivative = rhs_kernel(pre_dynamic_rhs, distribution, epar)
        diagnostics = KineticDynamicDiagnostics(
            induction=InductionDiagnostics(
                subterms=induction_plan.subterms,
                math_ops=("production_dynamic_induction_kernel",)
                if induction_arrays.get("production_dynamic_rhs")
                else (),
                field_name=induction_plan.field_name,
                coefficient_name=induction_plan.coefficient_name,
            )
        )
        return derivative, diagnostics
    if (
        induction_arrays.get("production_dynamic_rhs")
        and distribution.ndim == 5
        and epar is not None
        and epar.ndim == 2
    ):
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
