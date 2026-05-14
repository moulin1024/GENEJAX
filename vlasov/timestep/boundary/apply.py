"""Apply Vlasov boundary conditions.

The functions in this module operate on state/context objects by attribute
name. That keeps them usable from both the current CPU timestep prototype and
the planned device-runtime/GPU timestep path.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any


def _size(array: Any) -> int:
    return int(getattr(array, "size", 0))


def apply_genex_dirichlet_boundary(state: Any, initial: Any, context: Any) -> Any:
    """Apply GENEX Dirichlet/sheath boundary semantics.

    GENEX keeps distribution-function boundary values fixed from the initial
    condition and zeros electromagnetic field quantities outside the compute
    mask. In this Python mesh, compute points are the active non-boundary
    points, while boundary and ghost points form the non-compute mask.
    """
    state_out = state
    if _size(context.boundary_points):
        bnd = context.boundary_points
        state_out = replace(
            state_out,
            distribution=state_out.distribution.at[:, :, bnd, :, :].set(initial.distribution[:, :, bnd, :, :]),
            density=state_out.density.at[:, :, bnd].set(initial.density[:, :, bnd]),
            temperature=state_out.temperature.at[:, :, bnd].set(initial.temperature[:, :, bnd]),
        )
    if _size(context.ghost_points):
        ghosts = context.ghost_points
        state_out = replace(
            state_out,
            distribution=state_out.distribution.at[:, :, ghosts, :, :].set(0.0),
            density=state_out.density.at[:, :, ghosts].set(0.0),
            temperature=state_out.temperature.at[:, :, ghosts].set(0.0),
        )
    if _size(context.non_compute_points):
        non_compute = context.non_compute_points
        state_out = replace(
            state_out,
            electrostatic_potential=state_out.electrostatic_potential.at[:, non_compute].set(0.0),
            parallel_vector_potential=state_out.parallel_vector_potential.at[:, non_compute].set(0.0),
            parallel_magnetic_perturbation=state_out.parallel_magnetic_perturbation.at[:, non_compute].set(0.0),
            parallel_electric_field=state_out.parallel_electric_field.at[:, non_compute].set(0.0),
        )
    return state_out


def apply_ghost_zero_boundary(state: Any, context: Any) -> Any:
    """Zero ghost-cell state values and fields."""
    if not _size(context.ghost_points):
        return state
    ghosts = context.ghost_points
    return replace(
        state,
        distribution=state.distribution.at[:, :, ghosts, :, :].set(0.0),
        density=state.density.at[:, :, ghosts].set(0.0),
        temperature=state.temperature.at[:, :, ghosts].set(0.0),
        electrostatic_potential=state.electrostatic_potential.at[:, ghosts].set(0.0),
        parallel_vector_potential=state.parallel_vector_potential.at[:, ghosts].set(0.0),
        parallel_magnetic_perturbation=state.parallel_magnetic_perturbation.at[:, ghosts].set(0.0),
        parallel_electric_field=state.parallel_electric_field.at[:, ghosts].set(0.0),
    )


def apply_boundary_conditions(state: Any, initial: Any, context: Any) -> Any:
    """Dispatch the configured Vlasov boundary condition."""
    if context.boundary_condition_type in ("genex-dirichlet", "sheath"):
        return apply_genex_dirichlet_boundary(state, initial, context)
    if context.boundary_condition_type == "ghost-zero":
        return apply_ghost_zero_boundary(state, context)
    raise ValueError(f"unsupported boundary condition type: {context.boundary_condition_type!r}")
