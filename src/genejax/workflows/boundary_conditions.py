"""Boundary-condition layer for the functional runtime."""

from __future__ import annotations

from dataclasses import replace

from genejax.io.state import SimulationState, StaticContext


def apply_boundary_conditions(
    state: SimulationState,
    context: StaticContext,
) -> SimulationState:
    """Apply the current GENEX runtime boundary condition contract.

    The fixed audit case uses GENEX's default Dirichlet boundary condition.
    In ``op_bnd_cond_dir_cpu_s`` the distribution function is not modified;
    the operator masks Maxwell and Ohm-law buffers.  Maxwell buffers are built
    by ``compute_field_equation_inputs`` with the same mask semantics, so this
    state-level function is intentionally a no-op for the distribution and
    fields while still making the timestep boundary explicit.
    """

    return replace(
        state,
        metadata={
            **state.metadata,
            "boundary_condition": {
                "type": "dirichlet",
                "distribution": "unchanged",
                "maxwell_buffers": "masked_in_field_inputs",
            },
        },
    )
