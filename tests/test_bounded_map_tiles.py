import jax
import jax.numpy as jnp
import numpy as np
import pytest
from genejax.kinetic import _stencils


@pytest.mark.parametrize("rows", [128, 512, 1024])
def test_bounded_interpolation_tiles_match_full_gather(monkeypatch, rows):
    monkeypatch.setattr(_stencils, "_MAP_BATCH_ROWS", rows)
    rng = np.random.default_rng(43)
    values = jnp.asarray(rng.normal(size=(1031, 80)))
    indices = jnp.asarray(rng.integers(0, 1031, size=(1031, 16)))
    weights = jnp.asarray(rng.normal(size=(1031, 16)))
    expected = jnp.sum(weights[..., None] * values[indices], axis=1)
    actual = jax.jit(lambda x: _stencils.padded_map_apply(
        x, {"indices": indices, "data": weights}))(values)
    np.testing.assert_allclose(actual, expected, rtol=2.e-12, atol=2.e-12)
