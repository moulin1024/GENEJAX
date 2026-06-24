"""Shared 1D1V finite-difference grid helpers for MMS benchmarks."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ..array_backend import np, to_scalar

Array = Any


@dataclass(frozen=True)
class Grid:
    nx: int
    nv: int
    vmax: float
    x: Array
    v: Array
    dx: float
    dv: float
    d1_x: Array
    d2_x: Array
    d1_v: Array


def periodic_d1(n: int, spacing: float) -> Array:
    matrix = np.zeros((n, n), dtype=float)
    for i in range(n):
        matrix[i, (i + 1) % n] = 0.5 / spacing
        matrix[i, (i - 1) % n] = -0.5 / spacing
    return matrix


def periodic_d2(n: int, spacing: float) -> Array:
    matrix = np.zeros((n, n), dtype=float)
    inv_dx2 = 1.0 / (spacing * spacing)
    for i in range(n):
        matrix[i, i] = -2.0 * inv_dx2
        matrix[i, (i + 1) % n] = inv_dx2
        matrix[i, (i - 1) % n] = inv_dx2
    return matrix


def make_grid(nx: int, nv: int, vmax: float) -> Grid:
    dx = 2.0 * math.pi / int(nx)
    dv = 2.0 * float(vmax) / int(nv)
    x = dx * np.arange(int(nx), dtype=float)
    v = -float(vmax) + dv * np.arange(int(nv), dtype=float)
    return Grid(
        nx=int(nx),
        nv=int(nv),
        vmax=float(vmax),
        x=x,
        v=v,
        dx=dx,
        dv=dv,
        d1_x=periodic_d1(int(nx), dx),
        d2_x=periodic_d2(int(nx), dx),
        d1_v=periodic_d1(int(nv), dv),
    )


def integrate_v(grid: Grid, f: Array, weight: Array | float = 1.0) -> Array:
    return grid.dv * np.sum(f * weight, axis=1)


def moments(grid: Grid, f: Array) -> tuple[Array, Array, Array]:
    v = grid.v[None, :]
    density = integrate_v(grid, f)
    current = integrate_v(grid, f, v)
    energy2 = integrate_v(grid, f, v * v)
    return density, current, energy2


def l2_norm(array: Array, spacing: float | tuple[float, float]) -> float:
    scale = math.prod(spacing) if isinstance(spacing, tuple) else float(spacing)
    return math.sqrt(max(to_scalar(scale * np.sum(np.asarray(array) ** 2)), 0.0))


def relative_l2(error: Array, reference: Array, spacing: float | tuple[float, float]) -> float:
    denominator = l2_norm(reference, spacing)
    if denominator == 0.0:
        return l2_norm(error, spacing)
    return l2_norm(error, spacing) / denominator
