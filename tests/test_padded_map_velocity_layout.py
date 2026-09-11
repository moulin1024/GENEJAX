"""Spatial interpolation preserves scalar and batched velocity tensors."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from genejax.kinetic._stencils import padded_map_apply


@pytest.mark.parametrize("velocity_shape", [(), (40, 10), (20, 16)])
def test_padded_map_matches_explicit_weighted_neighbors(velocity_shape):
    rng = np.random.default_rng(42)
    values = rng.normal(size=(2, 11) + velocity_shape)
    indices = rng.integers(0, 11, size=(7, 16), dtype=np.int32)
    weights = rng.normal(size=(7, 16))
    weights[:, -3:] = 0.  # Include padded neighbors.
    expected = np.stack([
        sum(weights[row, k] * values[:, indices[row, k]] for k in range(16))
        for row in range(7)
    ], axis=1)
    actual = jax.jit(jax.vmap(padded_map_apply, in_axes=(0, None)))(
        jnp.asarray(values), {"indices": jnp.asarray(indices), "data": jnp.asarray(weights)},
    )
    np.testing.assert_allclose(actual, expected, rtol=1.e-12, atol=1.e-12)
