"""Runtime state-layout helpers for full toroidal states and plane slices."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from genejax.io.state import FieldState, SimulationState, SpeciesState, StaticContext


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


def exchange_toroidal_state(state: SimulationState, context: StaticContext) -> SimulationState:
    """Apply periodic toroidal exchange metadata.

    The runtime stores all phi planes in one process-local object, so there is
    no halo copy to perform.  Periodic indexing is applied by slicing wrappers
    and future toroidal y-map kernels.
    """

    _require_toroidal_state(state, context)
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
        raise ValueError("slice_state_phi requires a full toroidal state")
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


def _require_toroidal_state(state: SimulationState, context: StaticContext) -> None:
    if not _is_toroidal_state(state):
        raise ValueError("expected a full toroidal state")
    n_phi = int(context.equilibrium.phi.size)
    if int(np.asarray(state.fields.phi).shape[0]) != n_phi:
        raise ValueError(f"field state has n_phi={np.asarray(state.fields.phi).shape[0]}, expected {n_phi}")
    for item in state.species:
        if int(np.asarray(item.distribution).shape[0]) != n_phi:
            raise ValueError(f"species {item.name!r} has n_phi={item.distribution.shape[0]}, expected {n_phi}")
