"""GENEX dynamic Vlasov RHS."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp


def species_prefac_dynamic(species: tuple[Any, ...]) -> jax.Array:
    mass = jnp.asarray([sp.mass for sp in species], dtype=jnp.float64)
    charge = jnp.asarray([sp.charge for sp in species], dtype=jnp.float64)
    temp_scaling = jnp.asarray([sp.temp_scaling for sp in species], dtype=jnp.float64)
    return charge / jnp.sqrt(2.0 * mass * temp_scaling)


def _fourth_order_vp_derivative(values: jax.Array, vp: jax.Array) -> jax.Array:
    prefac = 1.0 / (vp[1] - vp[0])
    padded = jnp.pad(values, ((0, 0), (0, 0), (0, 0), (2, 2), (0, 0)), mode="edge")
    return prefac * (
        (-1.0 / 12.0) * padded[:, :, :, 4:, :]
        + (2.0 / 3.0) * padded[:, :, :, 3:-1, :]
        - (2.0 / 3.0) * padded[:, :, :, 1:-3, :]
        + (1.0 / 12.0) * padded[:, :, :, :-4, :]
    )


@jax.jit
def dynamic_rhs(
    distribution: jax.Array,
    e_parallel: jax.Array,
    vp: jax.Array,
    prefac_norm: jax.Array,
    compute_points: jax.Array,
) -> jax.Array:
    """Compute GENEX dynamic RHS induction term."""

    f = jnp.take(distribution, compute_points, axis=2)
    dfdvp = _fourth_order_vp_derivative(f, vp)
    epar_compute = jnp.take(e_parallel, compute_points, axis=1)
    rhs_compute = prefac_norm[:, None, None, None, None] * epar_compute[None, :, :, None, None] * dfdvp
    return jnp.zeros_like(distribution).at[:, :, compute_points, :, :].set(rhs_compute)


def compute_dynamic_rhs(*, distribution: jax.Array, e_parallel: jax.Array, config: Any, context: Any) -> jax.Array:
    return dynamic_rhs(
        distribution,
        e_parallel,
        context.vp,
        species_prefac_dynamic(config.species),
        context.compute_points,
    )
