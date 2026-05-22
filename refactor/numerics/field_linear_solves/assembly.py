"""Pure field-equation assembly functions for the refactor package."""

from __future__ import annotations

from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np

from .types import (
    FieldMeshState,
    LegacyConfigSnapshot,
    LegacyContextSnapshot,
    LegacyMeshSnapshot,
    LegacyNormalizationSnapshot,
    LegacySpeciesSnapshot,
    PlaneSystemBatch,
)


def _species_arrays(
    species: tuple[LegacySpeciesSnapshot, ...],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    mass = jnp.asarray([sp.mass for sp in species], dtype=jnp.float64)
    charge = jnp.asarray([sp.charge for sp in species], dtype=jnp.float64)
    temp_scaling = jnp.asarray([sp.temp_scaling for sp in species], dtype=jnp.float64)
    return mass, charge, temp_scaling


def _prefac_bps(
    species: tuple[LegacySpeciesSnapshot, ...],
    normalization: LegacyNormalizationSnapshot,
) -> jax.Array:
    mass, charge, temp_scaling = _species_arrays(species)
    return (
        jnp.sqrt(2.0 * mass * temp_scaling)
        * float(normalization.rho_ref)
        / (charge * float(normalization.l_ref))
    )


def _prefac_co_qn(
    species: tuple[LegacySpeciesSnapshot, ...],
    normalization: LegacyNormalizationSnapshot,
) -> jax.Array:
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
    s = (slice(None), None, None, None, None)
    p = (None, None, slice(None), None, None)
    v = (None, None, None, slice(None), None)
    m = (None, None, None, None, slice(None))
    b_parallel_star = absB[p] + prefac_bps[s] * vp[v] * curl_normb_y[p]
    area = jnp.pi * vp_weights[v] * mu_weights[m] * b_parallel_star
    geometry = jacobian[p] / (absB[p] * absB[p])
    co_species = jnp.sum(distribution * area * geometry * prefac_co_qn[s], axis=(3, 4))
    return jnp.sum(co_species, axis=0)


def linear_polarization_coefficient(
    mesh: LegacyMeshSnapshot,
    config: LegacyConfigSnapshot,
    n_phi: int,
) -> jax.Array:
    jacobian = jnp.asarray(mesh.point_r, dtype=jnp.float64)
    absB = jnp.asarray(mesh.point_absB, dtype=jnp.float64)
    prefac = (float(config.normalization.rho_ref) / float(config.normalization.l_ref)) ** 2
    co = prefac * jacobian / (absB * absB)
    return jnp.broadcast_to(co[None, :], (int(n_phi), int(mesh.n_points)))


def quasineutrality_xi_lambda(
    mesh: LegacyMeshSnapshot,
    field_mesh: FieldMeshState,
) -> tuple[np.ndarray, np.ndarray]:
    jacobian = np.asarray(mesh.point_r, dtype=np.float64)
    point_not_in_target = mesh.point_not_in_target
    if point_not_in_target is None:
        not_in_target = np.ones(field_mesh.inner0.size, dtype=bool)
    else:
        not_in_target = np.asarray(point_not_in_target, dtype=np.int16)[field_mesh.inner0] == 1
    xi = np.where(not_in_target, 1.0 / jacobian[field_mesh.inner0], 0.0)
    lambda_ = np.where(not_in_target, 0.0, 1.0)
    return xi.astype(np.float64, copy=False), lambda_.astype(np.float64, copy=False)


def compute_quasineutrality_coefficients(
    *,
    distribution: jax.Array,
    charge_density: jax.Array | np.ndarray,
    mesh: LegacyMeshSnapshot,
    config: LegacyConfigSnapshot,
    context: LegacyContextSnapshot,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
    field_mesh: FieldMeshState,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_phi = int(distribution.shape[1])
    if config.static_rhs.with_nlin_polarization:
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
    xi, lambda_ = quasineutrality_xi_lambda(mesh, field_mesh)
    return (
        np.asarray(jax.device_get(co), dtype=np.float64),
        xi,
        lambda_,
        np.asarray(charge_density, dtype=np.float64),
    )


def build_quasineutrality_system_batch(
    *,
    distribution: jax.Array,
    charge_density: jax.Array | np.ndarray,
    mesh: LegacyMeshSnapshot,
    config: LegacyConfigSnapshot,
    context: LegacyContextSnapshot,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
    field_mesh: FieldMeshState,
    boundary_values: Optional[np.ndarray] = None,
) -> PlaneSystemBatch:
    co, xi, lambda_, rhs = compute_quasineutrality_coefficients(
        distribution=distribution,
        charge_density=charge_density,
        mesh=mesh,
        config=config,
        context=context,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
        field_mesh=field_mesh,
    )
    return PlaneSystemBatch(
        name="quasineutrality",
        co=co,
        xi=xi,
        lambda_=lambda_,
        rhs=rhs,
        boundary_values=boundary_values,
    )


def _target_aware_inner_coefficients(
    mesh: LegacyMeshSnapshot,
    inner0: np.ndarray,
    xi_non_target: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    point_not_in_target = mesh.point_not_in_target
    if point_not_in_target is None:
        not_in_target = np.ones(inner0.size, dtype=bool)
    else:
        not_in_target = np.asarray(point_not_in_target, dtype=np.int16)[inner0] == 1
    xi = np.where(not_in_target, xi_non_target, 0.0)
    lambda_ = np.where(not_in_target, 0.0, 1.0)
    return xi.astype(np.float64, copy=False), lambda_.astype(np.float64, copy=False)


def build_ampere_system_batch(
    *,
    rhs_by_phi: jax.Array | np.ndarray,
    mesh: LegacyMeshSnapshot,
    config: LegacyConfigSnapshot,
    field_mesh: FieldMeshState,
    boundary_values: Optional[np.ndarray] = None,
) -> PlaneSystemBatch:
    jacobian = np.asarray(mesh.point_r, dtype=np.float64)
    prefac = (float(config.normalization.rho_ref) / float(config.normalization.l_ref)) ** 2
    xi, lambda_ = _target_aware_inner_coefficients(
        mesh,
        field_mesh.inner0,
        xi_non_target=prefac / jacobian[field_mesh.inner0],
    )
    rhs = np.asarray(rhs_by_phi, dtype=np.float64)
    return PlaneSystemBatch(
        name="ampere",
        co=jacobian,
        xi=xi,
        lambda_=lambda_,
        rhs=rhs,
        boundary_values=boundary_values,
    )


def _build_ohms_xi(
    mesh: LegacyMeshSnapshot,
    config: LegacyConfigSnapshot,
    inner0: np.ndarray,
) -> np.ndarray:
    jacobian = np.asarray(mesh.point_r, dtype=np.float64)
    prefac = (float(config.normalization.rho_ref) / float(config.normalization.l_ref)) ** 2
    xi, _ = _target_aware_inner_coefficients(mesh, inner0, xi_non_target=prefac / jacobian[inner0])
    return xi


def _target_aware_ohms_lambda(
    mesh: LegacyMeshSnapshot,
    inner0: np.ndarray,
    lambda_by_point: np.ndarray,
) -> np.ndarray:
    values = np.asarray(lambda_by_point, dtype=np.float64)[inner0]
    point_not_in_target = mesh.point_not_in_target
    if point_not_in_target is None:
        return values
    not_in_target = np.asarray(point_not_in_target, dtype=np.int16)[inner0] == 1
    return np.where(not_in_target, values, 1.0).astype(np.float64, copy=False)


def build_ohms_law_system_batch(
    *,
    lambda_by_phi: np.ndarray,
    rhs_by_phi: np.ndarray,
    mesh: LegacyMeshSnapshot,
    config: LegacyConfigSnapshot,
    field_mesh: FieldMeshState,
    boundary_values: Optional[np.ndarray] = None,
) -> PlaneSystemBatch:
    lambda_input = np.asarray(lambda_by_phi, dtype=np.float64)
    rhs = np.asarray(rhs_by_phi, dtype=np.float64)
    if lambda_input.shape != rhs.shape:
        raise ValueError(
            "Ohm lambda shape %r does not match RHS shape %r"
            % (lambda_input.shape, rhs.shape)
        )
    lambda_planes = np.stack(
        [
            _target_aware_ohms_lambda(mesh, field_mesh.inner0, lambda_input[k])
            for k in range(lambda_input.shape[0])
        ],
        axis=0,
    )
    xi = _build_ohms_xi(mesh, config, field_mesh.inner0)
    co = np.asarray(mesh.point_r, dtype=np.float64)
    return PlaneSystemBatch(
        name="ohms_law",
        co=co,
        xi=xi,
        lambda_=lambda_planes,
        rhs=rhs,
        boundary_values=boundary_values,
    )


@jax.jit
def solve_b_parallel(b_bpar_eq: jax.Array) -> jax.Array:
    return jnp.array(b_bpar_eq, copy=True)
