"""GENEX quasineutrality field-equation coefficients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class QuasineutralitySystem:
    """Per-plane coefficients and RHS for the electrostatic field equation."""

    co: jax.Array
    xi: np.ndarray
    lambda_: np.ndarray
    rhs: jax.Array


def _species_arrays(species: tuple[Any, ...]) -> tuple[jax.Array, jax.Array, jax.Array]:
    mass = jnp.asarray([sp.mass for sp in species], dtype=jnp.float64)
    charge = jnp.asarray([sp.charge for sp in species], dtype=jnp.float64)
    temp_scaling = jnp.asarray([sp.temp_scaling for sp in species], dtype=jnp.float64)
    return mass, charge, temp_scaling


def _prefac_bps(species: tuple[Any, ...], normalization: Any) -> jax.Array:
    mass, charge, temp_scaling = _species_arrays(species)
    return (
        jnp.sqrt(2.0 * mass * temp_scaling)
        * float(normalization.rho_ref)
        / (charge * float(normalization.l_ref))
    )


def _prefac_co_qn(species: tuple[Any, ...], normalization: Any) -> jax.Array:
    mass, _, _ = _species_arrays(species)
    return (float(normalization.rho_ref) / float(normalization.l_ref)) ** 2 * mass


@jax.jit
def nonlinear_polarization_coefficient(
    distribution: jax.Array,
    absB: jax.Array,
    curl_normb_y: jax.Array,
    jacobian: jax.Array,
    vp: jax.Array,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
    prefac_bps: jax.Array,
    prefac_co_qn: jax.Array,
) -> jax.Array:
    """Compute GENEX ``co_qn_eq`` for nonlinear polarization.

    This translates the non-spectral ``op_mom_maxwells_eq_cpu_s.f90`` update:

    ``co_qn += prefac_co_qn_s * f_s * pi * vpw * muw * B_parallel_star
              * jacobian / absB**2``.
    """

    s = (slice(None), None, None, None, None)
    p = (None, None, slice(None), None, None)
    v = (None, None, None, slice(None), None)
    m = (None, None, None, None, slice(None))
    b_parallel_star = absB[p] + prefac_bps[s] * vp[v] * curl_normb_y[p]
    area = jnp.pi * vp_weights[v] * mu_weights[m] * b_parallel_star
    geometry = jacobian[p] / (absB[p] * absB[p])
    co_species = jnp.sum(distribution * area * geometry * prefac_co_qn[s], axis=(3, 4))
    return jnp.sum(co_species, axis=0)


def linear_polarization_coefficient(mesh: Any, config: Any, n_phi: int) -> jax.Array:
    """Return GENEX ``co_initial`` broadcast over toroidal planes."""

    jacobian = jnp.asarray(mesh.point_r, dtype=jnp.float64)
    absB = jnp.asarray(mesh.point_absB, dtype=jnp.float64)
    prefac = (float(config.normalization.rho_ref) / float(config.normalization.l_ref)) ** 2
    co = prefac * jacobian / (absB * absB)
    return jnp.broadcast_to(co[None, :], (int(n_phi), int(mesh.n_points)))


def quasineutrality_xi_lambda(mesh: Any, paccx_mesh: Any) -> tuple[np.ndarray, np.ndarray]:
    """Build GENEX qn ``xi`` and ``lambda`` arrays for paccx inner rows.

    GENEX uses ``xi = 1 / jacobian`` and ``lambda = 0`` away from target
    points, and ``xi = 0`` and ``lambda = 1`` on target rows. Old restart
    files do not carry ``point_not_in_target`` and fall back to all non-target.
    """

    inner0 = np.asarray(paccx_mesh.inner_indices, dtype=np.int64) - 1
    jacobian = np.asarray(mesh.point_r, dtype=np.float64)
    point_not_in_target = getattr(mesh, "point_not_in_target", None)
    if point_not_in_target is None:
        not_in_target = np.ones(inner0.size, dtype=bool)
    else:
        not_in_target = np.asarray(point_not_in_target, dtype=np.int16)[inner0] == 1
    xi = np.where(not_in_target, 1.0 / jacobian[inner0], 0.0)
    lambda_ = np.where(not_in_target, 0.0, 1.0)
    return xi, lambda_


def build_quasineutrality_system(
    *,
    distribution: jax.Array,
    charge_density: jax.Array,
    mesh: Any,
    config: Any,
    paccx_mesh: Any,
    context: Any,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
) -> QuasineutralitySystem:
    """Build the electrostatic quasineutrality system for one timestep state."""

    n_phi = int(distribution.shape[1])
    if bool(getattr(config.static_rhs, "with_nlin_polarization", True)):
        co = nonlinear_polarization_coefficient(
            distribution,
            jnp.asarray(mesh.point_absB, dtype=jnp.float64),
            jnp.asarray(mesh.point_curl_normb_y, dtype=jnp.float64),
            jnp.asarray(mesh.point_r, dtype=jnp.float64),
            context.vp,
            vp_weights,
            mu_weights,
            _prefac_bps(config.species, config.normalization),
            _prefac_co_qn(config.species, config.normalization),
        )
    else:
        co = linear_polarization_coefficient(mesh, config, n_phi)
    xi, lambda_ = quasineutrality_xi_lambda(mesh, paccx_mesh)
    return QuasineutralitySystem(co=co, xi=xi, lambda_=lambda_, rhs=charge_density)
