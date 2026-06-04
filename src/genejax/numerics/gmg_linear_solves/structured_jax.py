"""Structured tile layout conversion helpers.

The structured GMG solver backend has been retired.  This module remains as a
small compatibility layer for code that converts between compressed mesh fields
and dense Cartesian tiles.
"""

from __future__ import annotations

import jax.numpy as jnp


def _compressed_to_dense_batched(values, structured):
    return jnp.zeros(
        (
            values.shape[0],
            int(structured["shape_i"]),
            int(structured["shape_j"]),
        ),
        dtype=values.dtype,
    ).at[:, structured["local_i"], structured["local_j"]].set(values, unique_indices=True)


def _dense_to_compressed_batched(values, structured):
    return values[:, structured["local_i"], structured["local_j"]]


def compressed_fields_to_structured_tiles(values, static):
    """Convert toroidal compressed fields ``(..., n_mesh)`` to structured RZ tiles."""

    structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    if values.ndim >= 2 and values.shape[-2:] == (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
    ):
        return values
    leading = values.shape[:-1]
    flat = values.reshape((-1, values.shape[-1]))
    tiled = _compressed_to_dense_batched(flat, structured)
    return tiled.reshape(tuple(leading) + tiled.shape[1:])


def structured_tiles_to_compressed_fields(values, static):
    """Convert structured RZ tile fields ``(..., n_i, n_j)`` to compressed point fields."""

    structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    if values.ndim >= 1 and values.shape[-1] == int(structured["local_i"].shape[0]):
        return values
    leading = values.shape[:-2]
    flat = values.reshape((-1,) + values.shape[-2:])
    compressed = _dense_to_compressed_batched(flat, structured)
    return compressed.reshape(tuple(leading) + compressed.shape[1:])


def compressed_distribution_to_structured_tiles(values, static):
    """Convert distribution values ``(..., n_mesh, n_vp, n_mu)`` to structured RZ tiles."""

    structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    tile_shape = (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
    )
    if values.ndim >= 4 and values.shape[-4:-2] == tile_shape:
        return values
    leading = values.shape[:-3]
    n_vp = int(values.shape[-2])
    n_mu = int(values.shape[-1])
    flat = values.reshape((-1, values.shape[-3], n_vp, n_mu))
    tiled = jnp.zeros(
        (
            flat.shape[0],
            tile_shape[0],
            tile_shape[1],
            n_vp,
            n_mu,
        ),
        dtype=values.dtype,
    ).at[:, structured["local_i"], structured["local_j"], :, :].set(flat, unique_indices=True)
    return tiled.reshape(tuple(leading) + tiled.shape[1:])


def structured_distribution_to_compressed(values, static):
    """Convert distribution values ``(..., n_i, n_j, n_vp, n_mu)`` to compressed mesh layout."""

    structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    n_mesh = int(structured["local_i"].shape[0])
    if values.ndim >= 3 and values.shape[-3] == n_mesh:
        return values
    leading = values.shape[:-4]
    flat = values.reshape((-1,) + values.shape[-4:])
    compressed = flat[:, structured["local_i"], structured["local_j"], :, :]
    return compressed.reshape(tuple(leading) + compressed.shape[1:])


def is_structured_distribution_tiles(values, static) -> bool:
    structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    return values.ndim >= 4 and values.shape[-4:-2] == (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
    )


def is_structured_field_tiles(values, static) -> bool:
    structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    return values.ndim >= 2 and values.shape[-2:] == (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
    )
