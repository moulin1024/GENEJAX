"""GENEX non-spectral Vlasov moment operators."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp


def species_prefac_bps(species: tuple[Any, ...], normalization: Any) -> jax.Array:
    """Return the GENEX B_parallel-star species prefactor."""

    mass = jnp.asarray([sp.mass for sp in species], dtype=jnp.float64)
    charge = jnp.asarray([sp.charge for sp in species], dtype=jnp.float64)
    temp_scaling = jnp.asarray([sp.temp_scaling for sp in species], dtype=jnp.float64)
    return (
        jnp.sqrt(2.0 * mass * temp_scaling)
        * float(normalization.rho_ref)
        / (charge * float(normalization.l_ref))
    )


@jax.jit
def density_moment(
    distribution: jax.Array,
    absB: jax.Array,
    curl_normb_y: jax.Array,
    vp: jax.Array,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
    prefac_bps: jax.Array,
    compute_points: jax.Array,
) -> jax.Array:
    """Compute GENEX op_diag_mom_2d density moment on compute points.

    Formula translated from ``op_diag_mom_2d_cpu_s.f90``:

    ``n_s = sum_{vp,mu} pi * vpw * muw
            * (absB + prefac_bps_s * vp * curl_normb_y) * f_s``.

    Non-compute points are explicitly zeroed, matching GENEX's ``is_compute``
    factor in the diagnostic moment operator.
    """

    s = (slice(None), None, None, None, None)
    p = (None, None, slice(None), None, None)
    v = (None, None, None, slice(None), None)
    m = (None, None, None, None, slice(None))
    weights = (
        jnp.pi
        * vp_weights[v]
        * mu_weights[m]
        * (absB[p] + prefac_bps[s] * vp[v] * curl_normb_y[p])
    )
    density = jnp.sum(distribution * weights, axis=(3, 4))
    compute_mask = jnp.zeros((distribution.shape[2],), dtype=bool).at[compute_points].set(True)
    return jnp.where(compute_mask[None, None, :], density, 0.0)


@jax.jit
def charge_density_moment(density: jax.Array, charges: jax.Array) -> jax.Array:
    """Compute charge density from species density moments."""

    return jnp.tensordot(charges, density, axes=(0, 0))


def compute_density_and_charge(
    *,
    distribution: jax.Array,
    mesh: Any,
    config: Any,
    context: Any,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute density and charge-density moments for timestep field solve."""

    prefac_bps = species_prefac_bps(config.species, config.normalization)
    density = density_moment(
        distribution,
        jnp.asarray(mesh.point_absB, dtype=jnp.float64),
        jnp.asarray(mesh.point_curl_normb_y, dtype=jnp.float64),
        context.vp,
        vp_weights,
        mu_weights,
        prefac_bps,
        context.compute_points,
    )
    charges = jnp.asarray([sp.charge for sp in config.species], dtype=jnp.float64)
    return density, charge_density_moment(density, charges)
