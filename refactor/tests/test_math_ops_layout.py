from __future__ import annotations

import numpy as np

from genejax_refactor.math_ops.layout import mesh_array_to_tile, scatter_compressed_to_tile


def test_scatter_compressed_to_tile() -> None:
    import jax.numpy as jnp

    values = jnp.asarray([10.0, 20.0, 30.0])
    local_i = jnp.asarray([0, 1, 1])
    local_j = jnp.asarray([1, 0, 2])

    tiled = scatter_compressed_to_tile(values, local_i, local_j, tile_shape=(2, 3))

    expected = np.zeros((2, 3))
    expected[0, 1] = 10.0
    expected[1, 0] = 20.0
    expected[1, 2] = 30.0
    np.testing.assert_allclose(np.asarray(tiled), expected)


def test_mesh_array_to_tile_returns_existing_tile() -> None:
    import jax.numpy as jnp

    values = jnp.arange(6.0).reshape((2, 3))
    structured = {
        "local_i": jnp.asarray([0, 1, 1]),
        "local_j": jnp.asarray([1, 0, 2]),
    }

    tiled = mesh_array_to_tile(values, structured, tile_shape=(2, 3))

    assert tiled is values


def test_mesh_array_to_tile_uses_structured_metadata() -> None:
    import jax.numpy as jnp

    values = jnp.asarray([1.0, 2.0])
    structured = {
        "local_i": jnp.asarray([0, 1]),
        "local_j": jnp.asarray([0, 1]),
    }

    tiled = mesh_array_to_tile(values, structured, tile_shape=(2, 2))

    np.testing.assert_allclose(np.asarray(tiled), np.asarray([[1.0, 0.0], [0.0, 2.0]]))
