"""Velocity-space grid construction and quadrature weights."""

from __future__ import annotations

import numpy as np
from numpy.polynomial.laguerre import laggauss

from genejax.io.state import MeshConfig, VelocityGrid


def simpson_weights(points: np.ndarray) -> np.ndarray:
    """GENEX Simpson-edge quadrature weights for a uniform vp grid."""

    points = np.asarray(points, dtype=np.float64)
    n_points = points.size
    if n_points < 8:
        raise ValueError("GENEX Simpson vp quadrature requires at least 8 points")
    delta = float(points[1] - points[0])
    weights = np.ones(n_points, dtype=np.float64)
    weights[0] = 17.0 / 48.0
    weights[1] = 59.0 / 48.0
    weights[2] = 43.0 / 48.0
    weights[3] = 49.0 / 48.0
    weights[-4] = 49.0 / 48.0
    weights[-3] = 43.0 / 48.0
    weights[-2] = 59.0 / 48.0
    weights[-1] = 17.0 / 48.0
    return weights * delta


def trapezoidal_weights(points: np.ndarray) -> np.ndarray:
    """Return composite trapezoidal quadrature weights for sorted grid points."""
    points = np.asarray(points, dtype=np.float64)
    if points.size == 1:
        return np.ones(1, dtype=np.float64)
    weights = np.empty(points.size, dtype=np.float64)
    weights[0] = 0.5 * (points[1] - points[0])
    weights[-1] = 0.5 * (points[-1] - points[-2])
    weights[1:-1] = 0.5 * (points[2:] - points[:-2])
    return weights


def midpoint_weights(points: np.ndarray, *, quadratic: bool = False) -> np.ndarray:
    """Return uniform or sqrt-spaced (quadratic) midpoint quadrature weights."""
    points = np.asarray(points, dtype=np.float64)
    if points.size == 1:
        return np.ones(1, dtype=np.float64)
    if quadratic:
        sqrt_points = np.sqrt(points)
        return 2.0 * sqrt_points * float(sqrt_points[1] - sqrt_points[0])
    return np.full(points.size, float(points[1] - points[0]), dtype=np.float64)


def staggered_linspace(start: float, stop: float, n_points: int) -> np.ndarray:
    """Return cell-centered points evenly staggered between ``start`` and ``stop``."""
    dx = (float(stop) - float(start)) / int(n_points)
    return float(start) + dx * (np.arange(n_points, dtype=np.float64) + 0.5)


def gauss_laguerre_grid(n_points: int, length: float) -> tuple[np.ndarray, np.ndarray]:
    """GENEX/PARALLAX rescaled Gauss-Laguerre grid and weights."""

    if n_points == 1:
        return np.ones(1, dtype=np.float64), np.ones(1, dtype=np.float64)
    if n_points > 64:
        raise ValueError("GENEX Gauss-Laguerre mu quadrature supports at most 64 points")
    points, weights = laggauss(n_points)
    weights = weights * np.exp(points)
    rescale_factor = float(length) / float(np.sum(weights))
    return points * rescale_factor, weights * rescale_factor


def build_velocity_grid(mesh: MeshConfig) -> VelocityGrid:
    """Build velocity-space points and quadrature weights from mesh config."""

    if mesh.n_points_vp < 1:
        raise ValueError("n_points_vp must be positive")
    if mesh.n_points_mu < 1:
        raise ValueError("n_points_mu must be positive")

    vp = np.linspace(
        -float(mesh.length_vp),
        float(mesh.length_vp),
        int(mesh.n_points_vp),
        endpoint=True,
        dtype=np.float64,
    )
    match mesh.quad_type_vp:
        case "simpson":
            vp_weights = simpson_weights(vp)
        case "trapezoidal":
            vp_weights = trapezoidal_weights(vp)
        case "midpoint":
            vp_weights = midpoint_weights(vp)
        case _:
            raise ValueError(f"unsupported vp quadrature: {mesh.quad_type_vp!r}")

    match mesh.grid_type_mu:
        case "gauss-laguerre":
            mu, mu_weights = gauss_laguerre_grid(int(mesh.n_points_mu), float(mesh.length_mu))
        case "uniform":
            mu = staggered_linspace(0.0, float(mesh.length_mu), int(mesh.n_points_mu))
            mu_weights = midpoint_weights(mu)
        case "quadratic":
            sqrt_mu = staggered_linspace(0.0, np.sqrt(float(mesh.length_mu)), int(mesh.n_points_mu))
            mu = sqrt_mu * sqrt_mu
            mu_weights = midpoint_weights(mu, quadratic=True)
        case _:
            raise ValueError(f"unsupported mu grid type: {mesh.grid_type_mu!r}")

    return VelocityGrid(
        vp=vp,
        mu=mu,
        vp_weights=vp_weights,
        mu_weights=mu_weights,
        sqrt_mu=np.sqrt(mu),
        metadata={
            "schema": "genejax.workflows.velocity_grid.v1",
            "quad_type_vp": mesh.quad_type_vp,
            "grid_type_mu": mesh.grid_type_mu,
            "n_vp": int(mesh.n_points_vp),
            "n_mu": int(mesh.n_points_mu),
            "length_vp": float(mesh.length_vp),
            "length_mu": float(mesh.length_mu),
        },
    )
