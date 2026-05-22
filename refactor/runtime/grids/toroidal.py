"""Toroidal-state wrappers for the functional runtime."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset

from ..fields.solve import solve_fields_direct
from ..integrators.pipeline import rk4_step
from ..types import FieldState, SimulationState, SpeciesState, StaticContext


def load_genex_checkpoint_distribution_toroidal(
    checkpoint_path: Path,
    *,
    species_names: tuple[str, ...],
    time_index: int = 0,
) -> dict[str, np.ndarray]:
    """Load checkpoint distributions as ``(phi, mesh, vp, mu)`` arrays."""

    with Dataset(checkpoint_path) as dataset:
        raw = np.asarray(dataset["dist_func"][time_index], dtype=np.float64)
    return {
        name: raw[index].transpose(2, 3, 1, 0)
        for index, name in enumerate(species_names)
    }


def to_toroidal_state(state: SimulationState, context: StaticContext) -> SimulationState:
    """Promote a one-plane state to a full periodic toroidal state."""

    n_phi = int(context.equilibrium.phi.size)
    fields = FieldState(
        phi=np.broadcast_to(state.fields.phi, (n_phi, state.fields.phi.size)).copy(),
        apar=np.broadcast_to(state.fields.apar, (n_phi, state.fields.apar.size)).copy(),
        bpar=np.broadcast_to(state.fields.bpar, (n_phi, state.fields.bpar.size)).copy(),
    )
    species = tuple(
        replace(
            item,
            distribution=np.broadcast_to(
                item.distribution,
                (n_phi,) + item.distribution.shape,
            ).copy(),
        )
        for item in state.species
    )
    return replace(
        state,
        fields=fields,
        species=species,
        metadata={
            **state.metadata,
            "state_topology": "toroidal",
            "n_phi": n_phi,
            "distribution_axes": ("phi", "mesh", "vp", "mu"),
        },
    )


def exchange_toroidal_state(state: SimulationState, context: StaticContext) -> SimulationState:
    """Apply periodic toroidal exchange metadata.

    The runtime stores all phi planes in one process-local object, so there is
    no halo copy to perform.  Periodic indexing is applied by slicing wrappers
    and future toroidal y-map kernels.
    """

    return replace(
        state,
        metadata={
            **state.metadata,
            "phi_exchange": {
                "type": "periodic_global_state",
                "n_phi": int(context.equilibrium.phi.size),
            },
        },
    )


def rk4_step_toroidal(
    state: SimulationState,
    context: StaticContext,
    *,
    field_solver: str = "iterative",
    static_rhs_backend: str = "jax",
    collision_backend: str = "jax",
    ohms_law_backend: str = "iterative",
) -> tuple[SimulationState, dict[str, Any]]:
    """Advance a toroidal state by applying the RK4 stage flow per phi plane."""

    n_phi = int(context.equilibrium.phi.size)
    toroidal = state if _is_toroidal_state(state) else to_toroidal_state(state, context)
    toroidal = exchange_toroidal_state(toroidal, context)
    next_plane_states: list[SimulationState] = []
    plane_reports: list[dict[str, Any]] = []
    for phi_index in range(n_phi):
        plane_context = slice_context_phi(context, phi_index)
        plane_state = slice_state_phi(toroidal, phi_index)
        next_plane, diagnostics = rk4_step(
            plane_state,
            plane_context,
            field_solver=field_solver,
            static_rhs_backend=static_rhs_backend,
            collision_backend=collision_backend,
            ohms_law_backend=ohms_law_backend,
        )
        next_plane_states.append(next_plane)
        plane_reports.append(
            {
                "phi_index": phi_index,
                "diagnostics": diagnostics,
            }
        )
    next_state = stack_plane_states(next_plane_states, context)
    return (
        exchange_toroidal_state(next_state, context),
        {
            "schema": "genejax.refactor.runtime.rk4_toroidal_step.v1",
            "n_phi": n_phi,
            "plane_reports": plane_reports,
        },
    )


def solve_fields_direct_toroidal(
    state: SimulationState,
    context: StaticContext,
) -> tuple[FieldState, dict[str, Any]]:
    """Solve Maxwell fields independently on every phi plane."""

    toroidal = state if _is_toroidal_state(state) else to_toroidal_state(state, context)
    fields: list[FieldState] = []
    reports: list[dict[str, Any]] = []
    for phi_index in range(int(context.equilibrium.phi.size)):
        plane_fields, report = solve_fields_direct(
            slice_state_phi(toroidal, phi_index),
            slice_context_phi(context, phi_index),
        )
        fields.append(plane_fields)
        reports.append({"phi_index": phi_index, "field_solve": report})
    return (
        FieldState(
            phi=np.stack([item.phi for item in fields], axis=0),
            apar=np.stack([item.apar for item in fields], axis=0),
            bpar=np.stack([item.bpar for item in fields], axis=0),
        ),
        {
            "schema": "genejax.refactor.runtime.field_solve.toroidal_direct.v1",
            "n_phi": int(context.equilibrium.phi.size),
            "plane_reports": reports,
        },
    )


def slice_context_phi(context: StaticContext, phi_index: int) -> StaticContext:
    """Return a context view with 1D masks for a single phi plane."""

    all_masks = context.metadata.get("mesh_masks_all_phi")
    if all_masks is None:
        return context
    masks = {
        key: np.asarray(value[phi_index])
        for key, value in all_masks.items()
    }
    metadata = {
        **context.metadata,
        "phi_index": int(phi_index),
        "mesh_masks": masks,
    }
    return replace(context, metadata=metadata)


def slice_state_phi(state: SimulationState, phi_index: int) -> SimulationState:
    """Return a one-plane state view from a toroidal state."""

    if not _is_toroidal_state(state):
        return state
    return replace(
        state,
        fields=FieldState(
            phi=np.asarray(state.fields.phi[phi_index], dtype=np.float64),
            apar=np.asarray(state.fields.apar[phi_index], dtype=np.float64),
            bpar=np.asarray(state.fields.bpar[phi_index], dtype=np.float64),
        ),
        species=tuple(
            replace(item, distribution=np.asarray(item.distribution[phi_index], dtype=np.float64))
            for item in state.species
        ),
        metadata={
            **state.metadata,
            "state_topology": "single_phi_slice",
            "phi_index": int(phi_index),
            "distribution_axes": ("mesh", "vp", "mu"),
        },
    )


def stack_plane_states(
    states: list[SimulationState],
    context: StaticContext,
) -> SimulationState:
    """Stack one-plane states into a toroidal state."""

    if not states:
        raise ValueError("cannot stack an empty state list")
    first = states[0]
    fields = FieldState(
        phi=np.stack([state.fields.phi for state in states], axis=0),
        apar=np.stack([state.fields.apar for state in states], axis=0),
        bpar=np.stack([state.fields.bpar for state in states], axis=0),
    )
    species = tuple(
        SpeciesState(
            name=first.species[index].name,
            distribution=np.stack(
                [state.species[index].distribution for state in states],
                axis=0,
            ),
        )
        for index in range(len(first.species))
    )
    return replace(
        first,
        fields=fields,
        species=species,
        metadata={
            **first.metadata,
            "state_topology": "toroidal",
            "n_phi": int(context.equilibrium.phi.size),
            "distribution_axes": ("phi", "mesh", "vp", "mu"),
        },
    )


def _is_toroidal_state(state: SimulationState) -> bool:
    return bool(state.species and np.asarray(state.species[0].distribution).ndim == 4)
