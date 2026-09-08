"""Weighted reduction contracts."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp


@dataclass(frozen=True)
class ReductionSpec:
    """Describe a weighted array reduction without physics semantics."""

    axes: tuple[str, ...]
    weight_name: str


def reduce_species_velocity(values, species_weights, velocity_weights, *, species_factor=None):
    """Reduce species, ``vp``, and ``mu`` axes while preserving plane/mesh axes."""

    if values.ndim == 6:
        if species_factor is None:
            return jnp.einsum("s,vl,psijvl->pij", species_weights, velocity_weights, values, optimize=True)
        return jnp.einsum(
            "s,s,vl,psijvl->pij",
            species_weights,
            species_factor,
            velocity_weights,
            values,
            optimize=True,
        )
    if values.ndim == 5:
        if species_factor is None:
            return jnp.einsum("s,vl,psmvl->pm", species_weights, velocity_weights, values, optimize=True)
        return jnp.einsum(
            "s,s,vl,psmvl->pm",
            species_weights,
            species_factor,
            velocity_weights,
            values,
            optimize=True,
        )
    raise ValueError(f"unsupported value rank: {values.ndim}")
