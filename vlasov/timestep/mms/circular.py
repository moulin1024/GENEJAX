"""Circular helical manufactured solution.

The spatial dependence uses the periodic helical phase
``alpha = m_pol * theta - n_tor * phi - omega * t`` on shifted circular
coordinates ``x = R - r0`` and ``z = Z``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from .sympy_circular import circular_mms_callables


@dataclass(frozen=True)
class CircularMmsConfig:
    enabled: bool = False
    geometry: str = "circular"
    r0: float = 1.0
    rhomin: float = 0.175
    rhomax: float = 0.375
    q: float = 1.0
    nrad: int = 1
    npol: int = 1
    ntor: int = 1
    omega: float = 1.0
    phi_amp: float = 1.0
    apar_amp: float = 0.35
    bpar_amp: float = 0.1
    apar_phase: float = 0.35
    phi_phase: float = 0.0
    bpar_phase: float = 0.7
    m_pol: int = 2
    n_tor: int = 1
    ballooning_amp: float = 0.45
    ballooning_theta0: float = 0.0
    harmonic_amp: float = 0.25
    harmonic_phase: float = 0.6
    flow_amp: float = 0.01
    temp_amp: float = 0.05
    force_fields_exact: bool = True
    source_distribution: bool = True


@dataclass(frozen=True)
class CircularFieldEquationSources:
    quasineutrality: jax.Array
    ampere: jax.Array
    ohms_law: jax.Array | None = None


def _field_args(mesh: Any, phi_grid: Any, cfg: CircularMmsConfig, t: float) -> tuple[Any, ...]:
    r = jnp.asarray(mesh.point_r, dtype=jnp.float64)[None, :]
    z = jnp.asarray(mesh.point_z, dtype=jnp.float64)[None, :]
    phi = jnp.asarray(phi_grid.phi, dtype=jnp.float64)[:, None]
    return (
        r,
        z,
        phi,
        jnp.asarray(float(t), dtype=jnp.float64),
        float(cfg.r0),
        float(cfg.rhomin),
        float(cfg.rhomax),
        float(cfg.nrad),
        float(cfg.npol),
        float(cfg.ntor),
        float(cfg.omega),
        float(cfg.phi_amp),
        float(cfg.apar_amp),
        float(cfg.bpar_amp),
        float(cfg.apar_phase),
        float(cfg.m_pol),
        float(cfg.n_tor),
        float(cfg.ballooning_amp),
        float(cfg.ballooning_theta0),
        float(cfg.harmonic_amp),
        float(cfg.harmonic_phase),
        float(cfg.phi_phase),
        float(cfg.bpar_phase),
    )


def exact_fields(mesh: Any, phi_grid: Any, cfg: CircularMmsConfig, t: float) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    expr = circular_mms_callables()
    args = _field_args(mesh, phi_grid, cfg, t)
    return (
        jnp.asarray(expr["phi"](*args), dtype=jnp.float64),
        jnp.asarray(expr["apar"](*args), dtype=jnp.float64),
        jnp.asarray(expr["bpar"](*args), dtype=jnp.float64),
        jnp.asarray(expr["epar"](*args), dtype=jnp.float64),
    )


def _field_with_derivatives(
    mesh: Any,
    phi_grid: Any,
    cfg: CircularMmsConfig,
    t: float,
    name: str,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    expr = circular_mms_callables()
    args = _field_args(mesh, phi_grid, cfg, t)
    return (
        jnp.asarray(expr[name](*args), dtype=jnp.float64),
        jnp.asarray(expr[f"{name}_R"](*args), dtype=jnp.float64),
        jnp.asarray(expr[f"{name}_Z"](*args), dtype=jnp.float64),
        jnp.asarray(expr[f"{name}_RR"](*args), dtype=jnp.float64),
        jnp.asarray(expr[f"{name}_ZZ"](*args), dtype=jnp.float64),
    )


def _full_inner_coefficients(mesh: Any, inner0: np.ndarray, xi_inner: np.ndarray, lambda_inner: np.ndarray) -> tuple[jax.Array, jax.Array]:
    n_points = int(mesh.n_points)
    xi = np.zeros(n_points, dtype=np.float64)
    lambda_ = np.zeros(n_points, dtype=np.float64)
    xi[np.asarray(inner0, dtype=np.int64)] = np.asarray(xi_inner, dtype=np.float64)
    lambda_[np.asarray(inner0, dtype=np.int64)] = np.asarray(lambda_inner, dtype=np.float64)
    return jnp.asarray(xi, dtype=jnp.float64), jnp.asarray(lambda_, dtype=jnp.float64)


def _target_aware_xi_lambda(
    mesh: Any,
    inner0: np.ndarray,
    *,
    xi_non_target: np.ndarray,
    lambda_non_target: np.ndarray | float,
) -> tuple[jax.Array, jax.Array]:
    inner0 = np.asarray(inner0, dtype=np.int64)
    point_not_in_target = getattr(mesh, "point_not_in_target", None)
    if point_not_in_target is None:
        not_in_target = np.ones(inner0.size, dtype=bool)
    else:
        not_in_target = np.asarray(point_not_in_target, dtype=np.int16)[inner0] == 1
    lambda_values = np.asarray(lambda_non_target, dtype=np.float64)
    if lambda_values.ndim == 0:
        lambda_values = np.full(inner0.size, float(lambda_values), dtype=np.float64)
    xi_inner = np.where(not_in_target, np.asarray(xi_non_target, dtype=np.float64), 0.0)
    lambda_inner = np.where(not_in_target, lambda_values, 1.0)
    return _full_inner_coefficients(mesh, inner0, xi_inner, lambda_inner)


def _co_gradients(co: jax.Array, mesh: Any) -> tuple[jax.Array, jax.Array]:
    neighbors = getattr(mesh, "neighbor_indices", None)
    if neighbors is None:
        return jnp.zeros_like(co), jnp.zeros_like(co)
    n = jnp.asarray(neighbors, dtype=jnp.int32)
    spacing_r = float(mesh.spacing_r)
    spacing_z = float(mesh.spacing_z)
    dco_dr = (
        (-1.0 / 12.0) * jnp.take(co, n[4, 2, :], axis=1)
        + (2.0 / 3.0) * jnp.take(co, n[3, 2, :], axis=1)
        - (2.0 / 3.0) * jnp.take(co, n[1, 2, :], axis=1)
        + (1.0 / 12.0) * jnp.take(co, n[0, 2, :], axis=1)
    ) / spacing_r
    dco_dz = (
        (-1.0 / 12.0) * jnp.take(co, n[2, 4, :], axis=1)
        + (2.0 / 3.0) * jnp.take(co, n[2, 3, :], axis=1)
        - (2.0 / 3.0) * jnp.take(co, n[2, 1, :], axis=1)
        + (1.0 / 12.0) * jnp.take(co, n[2, 0, :], axis=1)
    ) / spacing_z
    return dco_dr, dco_dz


def _continuous_field_equation_source(
    field: jax.Array,
    field_r: jax.Array,
    field_z: jax.Array,
    field_rr: jax.Array,
    field_zz: jax.Array,
    co: jax.Array,
    co_r: jax.Array,
    co_z: jax.Array,
    xi: jax.Array,
    lambda_: jax.Array,
) -> jax.Array:
    divergence = co_r * field_r + co_z * field_z + co * (field_rr + field_zz)
    return -xi[None, :] * divergence + lambda_[None, :] * field


def circular_field_equation_sources(
    *,
    init: Any,
    context: Any,
    cfg: CircularMmsConfig,
    t: float,
    qn_co: jax.Array,
    qn_xi: np.ndarray,
    qn_lambda: np.ndarray,
    ohms_lambda: jax.Array | None = None,
) -> CircularFieldEquationSources:
    """Evaluate continuous manufactured sources for the GENEX field PDEs.

    The scalar field equations use the same paccx/GENEX sign convention as
    ``build_paccx_system``:

    ``-xi * div(co * grad(u)) + lambda * u = source``.

    Source values are evaluated at mesh points and exact MMS values are still
    used only as boundary data in the linear solves.
    """

    inner0 = np.asarray(init.mesh.inner_points, dtype=np.int64)
    qn_xi_full, qn_lambda_full = _full_inner_coefficients(init.mesh, inner0, qn_xi, qn_lambda)
    phi, phi_r, phi_z, phi_rr, phi_zz = _field_with_derivatives(init.mesh, init.phi_grid, cfg, t, "phi")
    qn_co = jnp.asarray(qn_co, dtype=jnp.float64)
    qn_co_r, qn_co_z = _co_gradients(qn_co, init.mesh)
    qn_source = _continuous_field_equation_source(
        phi,
        phi_r,
        phi_z,
        phi_rr,
        phi_zz,
        qn_co,
        qn_co_r,
        qn_co_z,
        qn_xi_full,
        qn_lambda_full,
    )

    apar, apar_r, apar_z, apar_rr, apar_zz = _field_with_derivatives(init.mesh, init.phi_grid, cfg, t, "apar")
    r = jnp.asarray(init.mesh.point_r, dtype=jnp.float64)
    prefac = (float(init.config.normalization.rho_ref) / float(init.config.normalization.l_ref)) ** 2
    ampere_xi, ampere_lambda = _target_aware_xi_lambda(
        init.mesh,
        inner0,
        xi_non_target=prefac / np.asarray(init.mesh.point_r, dtype=np.float64)[inner0],
        lambda_non_target=0.0,
    )
    ampere_source = _continuous_field_equation_source(
        apar,
        apar_r,
        apar_z,
        apar_rr,
        apar_zz,
        r[None, :],
        jnp.ones_like(r)[None, :],
        jnp.zeros_like(r)[None, :],
        ampere_xi,
        ampere_lambda,
    )

    ohms_source = None
    if ohms_lambda is not None:
        epar, epar_r, epar_z, epar_rr, epar_zz = _field_with_derivatives(init.mesh, init.phi_grid, cfg, t, "epar")
        ohms_lambda_np = np.asarray(jax.device_get(ohms_lambda), dtype=np.float64)
        if ohms_lambda_np.ndim != 2:
            raise ValueError("ohms_lambda must have shape (n_phi, n_points)")
        ohms_rows = []
        xi_non_target = prefac / np.asarray(init.mesh.point_r, dtype=np.float64)[inner0]
        for k in range(ohms_lambda_np.shape[0]):
            xi_full, lambda_full = _target_aware_xi_lambda(
                init.mesh,
                inner0,
                xi_non_target=xi_non_target,
                lambda_non_target=ohms_lambda_np[k, inner0],
            )
            ohms_rows.append(
                _continuous_field_equation_source(
                    epar[k : k + 1],
                    epar_r[k : k + 1],
                    epar_z[k : k + 1],
                    epar_rr[k : k + 1],
                    epar_zz[k : k + 1],
                    r[None, :],
                    jnp.ones_like(r)[None, :],
                    jnp.zeros_like(r)[None, :],
                    xi_full,
                    lambda_full,
                )[0]
            )
        ohms_source = jnp.stack(ohms_rows, axis=0)

    return CircularFieldEquationSources(
        quasineutrality=qn_source,
        ampere=ampere_source,
        ohms_law=ohms_source,
    )


def exact_distribution(init: Any, cfg: CircularMmsConfig, t: float) -> tuple[jax.Array, jax.Array]:
    mesh = init.mesh
    velocity = init.velocity_grid
    phi_grid = init.phi_grid
    species = tuple(init.config.species)
    expr = circular_mms_callables()
    r = jnp.asarray(mesh.point_r, dtype=jnp.float64)[None, :, None, None]
    z = jnp.asarray(mesh.point_z, dtype=jnp.float64)[None, :, None, None]
    phi = jnp.asarray(phi_grid.phi, dtype=jnp.float64)[:, None, None, None]
    vp = jnp.asarray(velocity.vp, dtype=jnp.float64)[None, None, :, None]
    mu = jnp.asarray(velocity.mu, dtype=jnp.float64)[None, None, None, :]
    args = (
        r,
        z,
        phi,
        jnp.asarray(float(t), dtype=jnp.float64),
        float(cfg.r0),
        float(cfg.rhomin),
        float(cfg.rhomax),
        float(cfg.nrad),
        float(cfg.npol),
        float(cfg.ntor),
        float(cfg.omega),
        float(cfg.q),
        float(cfg.flow_amp),
        float(cfg.temp_amp),
        float(cfg.m_pol),
        float(cfg.n_tor),
        float(cfg.ballooning_amp),
        float(cfg.ballooning_theta0),
        float(cfg.harmonic_amp),
        float(cfg.harmonic_phase),
        float(cfg.phi_phase),
        float(cfg.apar_phase),
        float(cfg.bpar_phase),
        jnp.asarray([1.0 if sp.charge > 0.0 else -1.0 for sp in species], dtype=jnp.float64)[:, None, None, None, None],
        vp,
        mu,
    )
    return (
        jnp.asarray(expr["distribution"](*args), dtype=jnp.float64),
        jnp.asarray(expr["distribution_dt"](*args), dtype=jnp.float64),
    )


def circular_exact_state(init: Any, state_factory: type, cfg: CircularMmsConfig, t: float, vp_weights: jax.Array, mu_weights: jax.Array) -> Any:
    distribution, _ = exact_distribution(init, cfg, t)
    weights = vp_weights[None, None, None, :, None] * mu_weights[None, None, None, None, :]
    density = jnp.sum(distribution * weights, axis=(3, 4))
    temperature = jnp.zeros_like(density)
    phi, apar, bpar, epar = exact_fields(init.mesh, init.phi_grid, cfg, t)
    return state_factory(
        distribution=distribution,
        density=density,
        temperature=temperature,
        electrostatic_potential=phi,
        parallel_vector_potential=apar,
        parallel_magnetic_perturbation=bpar,
        parallel_electric_field=epar,
    )


def circular_source_corrected_rhs(
    *,
    init: Any,
    state: Any,
    raw_rhs: Any,
    exact_rhs: Any,
    state_factory: type,
    cfg: CircularMmsConfig,
    t: float,
    vp_weights: jax.Array,
    mu_weights: jax.Array,
) -> Any:
    _, distribution_dt = exact_distribution(init, cfg, t)
    source_distribution = distribution_dt - exact_rhs.distribution
    rhs_distribution = raw_rhs.distribution + source_distribution
    weights = vp_weights[None, None, None, :, None] * mu_weights[None, None, None, None, :]
    rhs_density = jnp.sum(rhs_distribution * weights, axis=(3, 4))
    rhs_temperature = jnp.zeros_like(rhs_density)
    return state_factory(
        distribution=rhs_distribution,
        density=rhs_density,
        temperature=rhs_temperature,
        electrostatic_potential=raw_rhs.electrostatic_potential,
        parallel_vector_potential=raw_rhs.parallel_vector_potential,
        parallel_magnetic_perturbation=raw_rhs.parallel_magnetic_perturbation,
        parallel_electric_field=raw_rhs.parallel_electric_field,
    )
