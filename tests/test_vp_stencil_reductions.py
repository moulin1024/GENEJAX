from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from genejax.jax.array_ops import (
    hyperdiffusion_4th,
    shifted_hyperdiffusion_reduction,
)


def test_shifted_hyperdiffusion_reduction_matches_materialized_reduction() -> None:
    values = jnp.asarray(np.arange(2 * 3 * 7 * 4, dtype=np.float32).reshape((2, 3, 7, 4)))
    weights = jnp.asarray(np.linspace(0.2, 1.5, 7 * 4, dtype=np.float32).reshape((7, 4)))
    prefac = jnp.asarray(0.037, dtype=jnp.float32)

    direct = jnp.einsum("...vl,vl->...", hyperdiffusion_4th(values, prefac), weights)
    reduced = shifted_hyperdiffusion_reduction(
        values,
        prefac,
        lambda target_v, source: jnp.einsum("...vl,vl->...", source, weights[target_v, :]),
    )

    assert jnp.allclose(reduced, direct, rtol=1.0e-6, atol=1.0e-5)
