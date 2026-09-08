"""Interpolation and gather/scatter contracts."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp


@dataclass(frozen=True)
class InterpolationSpec:
    """Backend-neutral interpolation metadata."""

    source_axes: tuple[str, ...]
    target_axes: tuple[str, ...]
    method: str


def gather_by_indices(values, indices, *, axis: int = -1):
    """Gather values along one axis using integer interpolation indices."""

    return jnp.take(values, indices, axis=axis)


def weighted_gather_sum(values, indices, weights, *, axis: int = -1):
    """Gather indexed values and sum them with interpolation weights.

    The last dimension of ``indices`` and ``weights`` is the interpolation
    stencil. Any preceding index dimensions are target-layout dimensions and
    are preserved.
    """

    gathered = gather_by_indices(values, indices, axis=axis)
    weights_array = jnp.asarray(weights, dtype=values.dtype)
    if weights_array.ndim == 0:
        return gathered * weights_array
    weight_shape = (1,) * (gathered.ndim - weights_array.ndim) + weights_array.shape
    weighted = gathered * jnp.reshape(weights_array, weight_shape)
    return jnp.sum(weighted, axis=-1)
