#!/usr/bin/env python3
"""Nonlinear 1D1V Vlasov-Poisson MMS problem specification."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ...array_backend import np, to_scalar

from .._grid import Grid, integrate_v as _integrate_v
from .._grid import l2_norm as _l2_norm
from .._grid import make_grid as _make_grid
from .._grid import relative_l2 as _relative_l2


Array = Any


@dataclass(frozen=True)
class ModelParams:
    force_coupling: float
    density_amp: float
    flow_amp: float
    temp_amp: float
    ripple_amp: float


@dataclass
class FieldState:
    phi: Array
    efield: Array
    density: Array
    charge: Array


def make_grid(nx: int, nv: int, vmax: float) -> Grid:
    return _make_grid(nx, nv, vmax)


def derivative_x(grid: Grid, value: Array) -> Array:
    return grid.d1_x @ value


def derivative_v(grid: Grid, value: Array) -> Array:
    return value @ grid.d1_v.T


def integrate_v(grid: Grid, f: Array, weight: Array | float = 1.0) -> Array:
    return _integrate_v(grid, f, weight)


def density(grid: Grid, f: Array) -> Array:
    return integrate_v(grid, f)


def poisson_operator(grid: Grid) -> Array:
    return -grid.d2_x


def poisson_solve(grid: Grid, charge: Array) -> Array:
    matrix = poisson_operator(grid)
    rhs = charge - np.mean(charge)
    augmented = np.zeros((grid.nx + 1, grid.nx + 1), dtype=float)
    augmented[:grid.nx, :grid.nx] = matrix
    augmented[:grid.nx, grid.nx] = 1.0
    augmented[grid.nx, :grid.nx] = 1.0
    rhs_augmented = np.zeros(grid.nx + 1, dtype=float)
    rhs_augmented[:grid.nx] = rhs
    solution = np.linalg.solve(augmented, rhs_augmented)
    return solution[:grid.nx]


def field_from_phi(grid: Grid, f: Array, phi: Array) -> FieldState:
    rho = density(grid, f)
    charge = rho - np.mean(rho)
    efield = -derivative_x(grid, phi)
    return FieldState(phi=phi, efield=efield, density=rho, charge=charge)


def field_solve(grid: Grid, _params: ModelParams, f: Array) -> FieldState:
    rho = density(grid, f)
    charge = rho - np.mean(rho)
    phi = poisson_solve(grid, charge)
    efield = -derivative_x(grid, phi)
    return FieldState(phi=phi, efield=efield, density=rho, charge=charge)


def _profiles(grid: Grid, params: ModelParams, time: float) -> tuple[Array, Array, Array]:
    x = grid.x
    n = (
        1.0
        + params.density_amp * (
            0.60 * np.sin(x - 0.70 * time)
            + 0.28 * np.cos(2.0 * x + 0.35 * time)
            + 0.18 * np.sin(3.0 * x - 1.10 * time)
        )
    )
    u = params.flow_amp * (
        0.75 * np.sin(2.0 * x + 0.40 * time)
        + 0.35 * np.cos(x - 1.30 * time)
    )
    temp = (
        1.0
        + params.temp_amp * (
            0.65 * np.cos(x + 0.50 * time)
            + 0.25 * np.sin(3.0 * x - 0.20 * time)
        )
    )
    if to_scalar(np.min(n)) <= 0.0 or to_scalar(np.min(temp)) <= 0.0:
        raise ValueError("manufactured density or temperature lost positivity")
    return n, u, temp


def exact_distribution(grid: Grid, params: ModelParams, time: float) -> Array:
    n, u, temp = _profiles(grid, params, time)
    v = grid.v[None, :]
    x = grid.x[:, None]
    thermal = np.sqrt(temp)[:, None]
    centered_v = (v - u[:, None]) / thermal
    maxwellian = (
        n[:, None]
        / np.sqrt(2.0 * math.pi * temp[:, None])
        * np.exp(-0.5 * centered_v * centered_v)
    )
    ripple = (
        1.0
        + params.ripple_amp
        * (
            0.55 * np.sin(2.0 * x - 0.80 * time) * np.sin(1.20 * v)
            + 0.35 * np.cos(3.0 * x + 0.60 * time) * np.cos(2.10 * v)
            + 0.25 * np.sin(x + 0.70 * v - 1.40 * time)
        )
    )
    return maxwellian * ripple


def exact_distribution_and_dt(grid: Grid,
                              params: ModelParams,
                              time: float) -> tuple[Array, Array]:
    step = 1.0e-5
    f_m2 = exact_distribution(grid, params, time - 2.0 * step)
    f_m1 = exact_distribution(grid, params, time - step)
    f_p1 = exact_distribution(grid, params, time + step)
    f_p2 = exact_distribution(grid, params, time + 2.0 * step)
    f = exact_distribution(grid, params, time)
    f_t = (f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * step)
    return f, f_t


def exact_field(grid: Grid, params: ModelParams, time: float) -> FieldState:
    f, _f_t = exact_distribution_and_dt(grid, params, time)
    return field_solve(grid, params, f)


def mms_source(grid: Grid, params: ModelParams, time: float) -> Array:
    f, f_t = exact_distribution_and_dt(grid, params, time)
    field = field_solve(grid, params, f)
    return (
        f_t
        + grid.v[None, :] * derivative_x(grid, f)
        + params.force_coupling * field.efield[:, None] * derivative_v(grid, f)
    )


def rhs_with_field(grid: Grid,
                   params: ModelParams,
                   time: float,
                   f: Array,
                   field: FieldState) -> Array:
    return (
        -grid.v[None, :] * derivative_x(grid, f)
        -params.force_coupling * field.efield[:, None] * derivative_v(grid, f)
        + mms_source(grid, params, time)
    )


def l2_norm(array: Array, spacing: float | tuple[float, float]) -> float:
    return _l2_norm(array, spacing)


def relative_l2(error: Array, reference: Array,
                spacing: float | tuple[float, float]) -> float:
    return _relative_l2(error, reference, spacing)


def weighted_dot(grid: Grid, left: Array, right: Array) -> float:
    return to_scalar(grid.dx * np.dot(left, right))


def weighted_norm(grid: Grid, value: Array) -> float:
    return math.sqrt(max(weighted_dot(grid, value, value), 0.0))
