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


def species_prefac_b_bpar(species: tuple[Any, ...], normalization: Any) -> jax.Array:
    """Return the GENEX ``b_bpar_eq`` species prefactor."""

    temp_scaling = jnp.asarray([sp.temp_scaling for sp in species], dtype=jnp.float64)
    return -0.5 * float(normalization.beta_ref) * temp_scaling


def species_prefac_b_ampere(species: tuple[Any, ...], normalization: Any) -> jax.Array:
    """Return the GENEX parallel-Ampere RHS species prefactor."""

    mass = jnp.asarray([sp.mass for sp in species], dtype=jnp.float64)
    charge = jnp.asarray([sp.charge for sp in species], dtype=jnp.float64)
    temp_scaling = jnp.asarray([sp.temp_scaling for sp in species], dtype=jnp.float64)
    return float(normalization.beta_ref) * charge * jnp.sqrt(temp_scaling / (2.0 * mass))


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
def b_parallel_rhs_moment(
    distribution: jax.Array,
    absB: jax.Array,
    curl_normb_y: jax.Array,
    vp: jax.Array,
    mu: jax.Array,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
    prefac_bps: jax.Array,
    prefac_b_bpar: jax.Array,
) -> jax.Array:
    """Compute GENEX non-spectral ``b_bpar_eq`` moment.

    Formula translated from ``op_mom_maxwells_eq_cpu_s.f90``:

    ``b_bpar = sum_s,vp,mu prefac_b_bpar_s * mu
               * pi * vpw * muw
               * (absB + prefac_bps_s * vp * curl_normb_y) * f_s``.

    GENEX stores this moment over the full local R/Z plane rather than masking
    it to compute points only.
    """

    s = (slice(None), None, None, None, None)
    p = (None, None, slice(None), None, None)
    v = (None, None, None, slice(None), None)
    m = (None, None, None, None, slice(None))
    area = (
        jnp.pi
        * vp_weights[v]
        * mu_weights[m]
        * (absB[p] + prefac_bps[s] * vp[v] * curl_normb_y[p])
    )
    weighted = distribution * area * mu[m] * prefac_b_bpar[s]
    return jnp.sum(weighted, axis=(0, 3, 4))


@jax.jit
def ampere_rhs_moment(
    distribution: jax.Array,
    absB: jax.Array,
    curl_normb_y: jax.Array,
    vp: jax.Array,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
    prefac_bps: jax.Array,
    prefac_b_ampere: jax.Array,
    compute_points: jax.Array,
) -> jax.Array:
    """Compute GENEX non-spectral ``b_amps_law`` moment on compute points."""

    s = (slice(None), None, None, None, None)
    p = (None, None, slice(None), None, None)
    v = (None, None, None, slice(None), None)
    m = (None, None, None, None, slice(None))
    area = (
        jnp.pi
        * vp_weights[v]
        * mu_weights[m]
        * (absB[p] + prefac_bps[s] * vp[v] * curl_normb_y[p])
    )
    rhs = jnp.sum(distribution * area * vp[v] * prefac_b_ampere[s], axis=(0, 3, 4))
    compute_mask = jnp.zeros((distribution.shape[2],), dtype=bool).at[compute_points].set(True)
    return jnp.where(compute_mask[None, :], rhs, 0.0)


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


def compute_b_parallel_rhs(
    *,
    distribution: jax.Array,
    mesh: Any,
    config: Any,
    context: Any,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
) -> jax.Array:
    """Compute the GENEX RHS moment for the ``B_parallel`` field equation."""

    return b_parallel_rhs_moment(
        distribution,
        jnp.asarray(mesh.point_absB, dtype=jnp.float64),
        jnp.asarray(mesh.point_curl_normb_y, dtype=jnp.float64),
        context.vp,
        context.mu,
        vp_weights,
        mu_weights,
        species_prefac_bps(config.species, config.normalization),
        species_prefac_b_bpar(config.species, config.normalization),
    )


def compute_ampere_rhs(
    *,
    distribution: jax.Array,
    mesh: Any,
    config: Any,
    context: Any,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
) -> jax.Array:
    """Compute the GENEX RHS moment for parallel Ampere's law."""

    return ampere_rhs_moment(
        distribution,
        jnp.asarray(mesh.point_absB, dtype=jnp.float64),
        jnp.asarray(mesh.point_curl_normb_y, dtype=jnp.float64),
        context.vp,
        vp_weights,
        mu_weights,
        species_prefac_bps(config.species, config.normalization),
        species_prefac_b_ampere(config.species, config.normalization),
        context.compute_points,
    )
