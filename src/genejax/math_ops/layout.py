"""Array layout conversion primitives."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp


@dataclass(frozen=True)
class TileScatterSpec:
    """Scatter compressed values into a two-dimensional tile."""

    tile_shape: tuple[int, int]
    local_i_name: str = "local_i"
    local_j_name: str = "local_j"


def scatter_compressed_to_tile(values, local_i, local_j, *, tile_shape: tuple[int, int]):
    """Scatter compressed one-dimensional values into a two-dimensional tile."""

    if values.ndim >= 2 and values.shape[-2:] == tuple(tile_shape):
        return values
    return jnp.zeros(tuple(tile_shape), dtype=values.dtype).at[local_i, local_j].set(values, unique_indices=True)


def mesh_array_to_tile(values, structured: dict[str, object], *, tile_shape: tuple[int, int]):
    """Scatter compressed mesh values using structured ``local_i/local_j`` metadata."""

    return scatter_compressed_to_tile(
        values,
        structured["local_i"],
        structured["local_j"],
        tile_shape=tile_shape,
    )
