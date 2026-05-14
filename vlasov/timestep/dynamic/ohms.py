"""GENEX Ohm's-law moments."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from vlasov.timestep.moments import species_prefac_bps


def species_prefac_ohms_lambda(species: tuple[Any, ...], normalization: Any) -> jax.Array:
    mass = jnp.asarray([sp.mass for sp in species], dtype=jnp.float64)
    charge = jnp.asarray([sp.charge for sp in species], dtype=jnp.float64)
    return 0.5 * float(normalization.beta_ref) * charge * charge / mass


def species_prefac_ohms_b(species: tuple[Any, ...], normalization: Any) -> jax.Array:
    mass = jnp.asarray([sp.mass for sp in species], dtype=jnp.float64)
    charge = jnp.asarray([sp.charge for sp in species], dtype=jnp.float64)
    temp_scaling = jnp.asarray([sp.temp_scaling for sp in species], dtype=jnp.float64)
    return 0.5 * float(normalization.beta_ref) * charge * jnp.sqrt(2.0 * temp_scaling / mass)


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
def ohms_law_moments(
    distribution: jax.Array,
    static_rhs_distribution: jax.Array,
    absB: jax.Array,
    curl_normb_y: jax.Array,
    vp: jax.Array,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
    prefac_bps: jax.Array,
    prefac_lambda: jax.Array,
    prefac_b: jax.Array,
    compute_points: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute GENEX ``lambda_ohms_law`` and ``b_ohms_law`` moments."""

    s = (slice(None), None, None, None, None)
    p = (None, None, slice(None), None, None)
    v = (None, None, None, slice(None), None)
    m = (None, None, None, None, slice(None))
    dfdvp = _fourth_order_vp_derivative(distribution, vp)
    area = (
        jnp.pi
        * vp_weights[v]
        * mu_weights[m]
        * (absB[p] + prefac_bps[s] * vp[v] * curl_normb_y[p])
    )
    lambda_ohms = -jnp.sum(prefac_lambda[s] * vp[v] * dfdvp * area, axis=(0, 3, 4))
    b_ohms = jnp.sum(prefac_b[s] * vp[v] * static_rhs_distribution * area, axis=(0, 3, 4))
    compute_mask = jnp.zeros((distribution.shape[2],), dtype=bool).at[compute_points].set(True)
    b_ohms = jnp.where(compute_mask[None, :], b_ohms, 0.0)
    return lambda_ohms, b_ohms


def compute_ohms_law_moments(
    *,
    distribution: jax.Array,
    static_rhs_distribution: jax.Array,
    mesh: Any,
    config: Any,
    context: Any,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    return ohms_law_moments(
        distribution,
        static_rhs_distribution,
        jnp.asarray(mesh.point_absB, dtype=jnp.float64),
        jnp.asarray(mesh.point_curl_normb_y, dtype=jnp.float64),
        context.vp,
        vp_weights,
        mu_weights,
        species_prefac_bps(config.species, config.normalization),
        species_prefac_ohms_lambda(config.species, config.normalization),
        species_prefac_ohms_b(config.species, config.normalization),
        context.compute_points,
    )
