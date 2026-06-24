#!/usr/bin/env python3
"""GENE-X-like 1D1V nonlinear MMS model primitives."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ... import galerkin

TOOLS_DIR = Path(__file__).resolve().parents[3]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import prototype_ohm_mms_1d1v as base
import scan_synthetic_turbulence_mms_local_feedback as synth


Array = np.ndarray
Grid = base.Grid


@dataclass(frozen=True)
class ModelParams:
    eps_phi: float
    eps_a: float
    eps_e: float
    chi_phi_amp: float
    chi_a_amp: float
    chi_e_amp: float
    chi_moment_amp: float
    mu_phi: float
    mu_a: float
    qn_coupling: float
    ampere_coupling: float
    ohm_coupling: float
    lambda_floor: float
    lambda_n: float
    lambda_e: float
    density_drive: float
    force_phi: float
    force_a: float
    force_e: float


@dataclass
class ThreeFieldState:
    phi: Array
    apar: Array
    epar: Array
    chi_phi: Array
    chi_a: Array
    chi_e: Array
    mu_phi: Array
    mu_a: Array
    density: Array
    current: Array
    energy2: Array
    b_qn: Array
    b_amp: Array
    b_ohm: Array
    reaction: Array
    force: Array

def make_grid(nx: int, nv: int, vmax: float) -> Grid:
    return base.make_grid(nx, nv, vmax)


def exact_distribution_and_dt(grid: Grid, time: float) -> tuple[Array, Array]:
    return synth.synthetic_distribution_and_dt(grid, time)


def derivative_x(grid: Grid, value: Array) -> Array:
    return grid.d1_x @ value


def derivative_v(grid: Grid, value: Array) -> Array:
    return value @ grid.d1_v.T


def integrate_v(grid: Grid, f: Array, weight: Array | float = 1.0) -> Array:
    return base.integrate_v(grid, f, weight)


def moments(grid: Grid, f: Array) -> tuple[Array, Array, Array]:
    return base.moments(grid, f)


def geometry_profile(grid: Grid, phase: float) -> Array:
    x = grid.x
    value = (
        0.70 * np.cos(x + phase)
        + 0.35 * np.sin(2.0 * x - 0.4 * phase)
        + 0.20 * np.cos(3.0 * x + 0.7 * phase)
    )
    value = value - np.mean(value)
    scale = max(float(np.max(np.abs(value))), 1.0e-14)
    return value / scale


def bounded_moment_profile(value: Array, factor: float) -> Array:
    centered = value - np.mean(value)
    return np.tanh(factor * centered)


def coefficient_fields(grid: Grid,
                       params: ModelParams,
                       density: Array,
                       current: Array,
                       energy2: Array) -> tuple[Array, Array, Array, Array, Array]:
    density_part = bounded_moment_profile(density, 3.0)
    current_part = bounded_moment_profile(current, 2.0)
    energy_part = bounded_moment_profile(energy2, 4.0)

    chi_phi = np.exp(
        params.chi_phi_amp * geometry_profile(grid, 0.20)
        + params.chi_moment_amp * (0.75 * density_part + 0.25 * energy_part)
    )
    chi_a = np.exp(
        params.chi_a_amp * geometry_profile(grid, 1.10)
        + params.chi_moment_amp * (0.70 * current_part + 0.30 * density_part)
    )
    chi_e = np.exp(
        params.chi_e_amp * geometry_profile(grid, 2.00)
        + params.chi_moment_amp * (0.50 * density_part
                                   + 0.30 * energy_part
                                   + 0.20 * current_part)
    )
    mu_phi = params.mu_phi * np.ones(grid.nx, dtype=float)
    mu_a = params.mu_a * np.ones(grid.nx, dtype=float)
    return chi_phi, chi_a, chi_e, mu_phi, mu_a


def variable_diffusion_matrix(grid: Grid, diffusion: Array) -> Array:
    matrix = np.zeros((grid.nx, grid.nx), dtype=float)
    right = 0.5 * (diffusion + np.roll(diffusion, -1))
    left = 0.5 * (diffusion + np.roll(diffusion, 1))
    inv_dx2 = 1.0 / (grid.dx * grid.dx)
    for i in range(grid.nx):
        matrix[i, i] = (right[i] + left[i]) * inv_dx2
        matrix[i, (i + 1) % grid.nx] = -right[i] * inv_dx2
        matrix[i, (i - 1) % grid.nx] = -left[i] * inv_dx2
    return matrix


def elliptic_solve_fd(grid: Grid,
                      diffusion: Array,
                      reaction: Array,
                      rhs: Array) -> Array:
    matrix = variable_diffusion_matrix(grid, diffusion) + np.diag(reaction)
    if float(np.max(np.abs(reaction))) > 0.0:
        return np.linalg.solve(matrix, rhs)

    rhs_zero_mean = rhs - np.mean(rhs)
    augmented = np.zeros((grid.nx + 1, grid.nx + 1), dtype=float)
    augmented[:grid.nx, :grid.nx] = matrix
    augmented[:grid.nx, grid.nx] = 1.0
    augmented[grid.nx, :grid.nx] = 1.0
    rhs_augmented = np.zeros(grid.nx + 1, dtype=float)
    rhs_augmented[:grid.nx] = rhs_zero_mean
    solution = np.linalg.solve(augmented, rhs_augmented)
    return solution[:grid.nx]


def elliptic_apply(grid: Grid,
                   diffusion: Array,
                   reaction: Array,
                   value: Array) -> Array:
    operator = variable_diffusion_matrix(grid, diffusion) + np.diag(reaction)
    return operator @ value



def reaction_from_moments(density: Array,
                          energy2: Array,
                          params: ModelParams) -> Array:
    reaction = (
        params.lambda_floor
        + params.lambda_n * density
        + params.lambda_e * energy2
    )
    minimum = float(np.min(reaction))
    if minimum <= 0.0:
        raise ValueError(f"Ohm reaction lost positivity: {minimum}")
    return reaction


def qn_rhs(density: Array, params: ModelParams) -> Array:
    return params.qn_coupling * (density - np.mean(density))


def ampere_rhs(current: Array, params: ModelParams) -> Array:
    return params.ampere_coupling * (current - np.mean(current))


def force_without_ohm(grid: Grid,
                      params: ModelParams,
                      phi: Array,
                      apar: Array) -> Array:
    return (
        -params.force_phi * derivative_x(grid, phi)
        -params.force_a * derivative_x(grid, apar)
    )


def total_force(grid: Grid,
                params: ModelParams,
                phi: Array,
                apar: Array,
                epar: Array) -> Array:
    return force_without_ohm(grid, params, phi, apar) + params.force_e * epar


def static_vlasov_rhs_without_ohm(grid: Grid,
                                  params: ModelParams,
                                  f: Array,
                                  phi: Array,
                                  apar: Array) -> Array:
    force = force_without_ohm(grid, params, phi, apar)
    return (
        -grid.v[None, :] * derivative_x(grid, f)
        -force[:, None] * derivative_v(grid, f)
    )


def ohm_rhs_from_static_rhs(grid: Grid,
                            params: ModelParams,
                            density: Array,
                            static_rhs: Array) -> Array:
    v = grid.v[None, :]
    rhs_moment = integrate_v(grid, static_rhs, v)
    density_part = params.density_drive * (density - np.mean(density))
    return params.ohm_coupling * (rhs_moment + density_part)


def solve_ohm(grid: Grid,
              params: ModelParams,
              chi_e: Array,
              reaction: Array,
              b_ohm: Array) -> Array:
    diffusion = params.eps_e * params.eps_e * chi_e
    return elliptic_solve_fd(grid, diffusion, reaction, b_ohm)


def field_solve(grid: Grid, params: ModelParams, f: Array) -> ThreeFieldState:
    density, current, energy2 = moments(grid, f)
    chi_phi, chi_a, chi_e, mu_phi, mu_a = coefficient_fields(
        grid, params, density, current, energy2)
    b_qn = qn_rhs(density, params)
    b_amp = ampere_rhs(current, params)
    phi = elliptic_solve_fd(grid,
                            params.eps_phi * params.eps_phi * chi_phi,
                            mu_phi,
                            b_qn)
    apar = elliptic_solve_fd(grid,
                             params.eps_a * params.eps_a * chi_a,
                             mu_a,
                             b_amp)
    reaction = reaction_from_moments(density, energy2, params)
    static_rhs = static_vlasov_rhs_without_ohm(grid, params, f, phi, apar)
    b_ohm = ohm_rhs_from_static_rhs(grid, params, density, static_rhs)
    epar = solve_ohm(grid, params, chi_e, reaction, b_ohm)
    force = total_force(grid, params, phi, apar, epar)
    return ThreeFieldState(
        phi=phi,
        apar=apar,
        epar=epar,
        chi_phi=chi_phi,
        chi_a=chi_a,
        chi_e=chi_e,
        mu_phi=mu_phi,
        mu_a=mu_a,
        density=density,
        current=current,
        energy2=energy2,
        b_qn=b_qn,
        b_amp=b_amp,
        b_ohm=b_ohm,
        reaction=reaction,
        force=force,
    )


def exact_field(grid: Grid, params: ModelParams, time: float) -> ThreeFieldState:
    f_exact, _ = exact_distribution_and_dt(grid, time)
    return field_solve(grid, params, f_exact)


def mms_source(grid: Grid, params: ModelParams, time: float) -> Array:
    f_exact, f_t = exact_distribution_and_dt(grid, time)
    field = exact_field(grid, params, time)
    return (
        f_t
        + grid.v[None, :] * derivative_x(grid, f_exact)
        + field.force[:, None] * derivative_v(grid, f_exact)
    )


def rhs_with_field(grid: Grid,
                   params: ModelParams,
                   time: float,
                   f: Array,
                   field: ThreeFieldState) -> Array:
    return (
        -grid.v[None, :] * derivative_x(grid, f)
        -field.force[:, None] * derivative_v(grid, f)
        + mms_source(grid, params, time)
    )


def l2_norm(array: Array, spacing: float | tuple[float, float]) -> float:
    return base.l2_norm(array, spacing)


def relative_l2(error: Array, reference: Array,
                spacing: float | tuple[float, float]) -> float:
    return base.relative_l2(error, reference, spacing)


def weighted_dot(grid: Grid, left: Array, right: Array) -> float:
    return galerkin.weighted_dot(left, right, grid.dx)


def weighted_norm(grid: Grid, value: Array) -> float:
    return galerkin.weighted_norm(value, grid.dx)
