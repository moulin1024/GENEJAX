"""Velocity and toroidal angle grids for Vlasov initialization."""

from __future__ import annotations

import numpy as np
from numpy.polynomial.laguerre import laggauss

from .types import PhiGrid, PhiGridConfig, VelocityGrid, VelocityGridConfig


def simpson_weights(points: np.ndarray) -> np.ndarray:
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


def midpoint_weights(points: np.ndarray) -> np.ndarray:
    if points.size == 1:
        return np.ones(1, dtype=np.float64)
    return np.full(points.size, float(points[1] - points[0]), dtype=np.float64)


def trapezoidal_weights(points: np.ndarray) -> np.ndarray:
    if points.size == 1:
        return np.ones(1, dtype=np.float64)
    weights = np.empty(points.size, dtype=np.float64)
    weights[0] = 0.5 * (points[1] - points[0])
    weights[-1] = 0.5 * (points[-1] - points[-2])
    weights[1:-1] = 0.5 * (points[2:] - points[:-2])
    return weights


def staggered_linspace(start: float, stop: float, n_points: int) -> np.ndarray:
    dx = (stop - start) / n_points
    return start + dx * (np.arange(n_points, dtype=np.float64) + 0.5)


def gauss_laguerre_grid(n_points: int, length: float) -> tuple[np.ndarray, np.ndarray]:
    if n_points == 1:
        return np.ones(1, dtype=np.float64), np.ones(1, dtype=np.float64)
    if n_points > 64:
        raise ValueError("GENEX Gauss-Laguerre mu quadrature supports at most 64 points")
    points, weights = laggauss(n_points)
    weights = weights * np.exp(points)
    rescale_factor = float(length) / float(np.sum(weights))
    return points * rescale_factor, weights * rescale_factor


def build_velocity_grid(config: VelocityGridConfig) -> VelocityGrid:
    if config.n_vp < 2 or config.n_mu < 2:
        raise ValueError("n_vp and n_mu must be at least 2")

    if config.length_vp is not None:
        vp = np.linspace(-float(config.length_vp), float(config.length_vp), config.n_vp, dtype=np.float64)
    else:
        vp = np.linspace(config.vp_min, config.vp_max, config.n_vp, dtype=np.float64)

    if config.quad_type_vp == "simpson":
        vp_weights = simpson_weights(vp)
    elif config.quad_type_vp == "trapezoidal":
        vp_weights = trapezoidal_weights(vp)
    elif config.quad_type_vp == "midpoint":
        vp_weights = midpoint_weights(vp)
    else:
        raise ValueError("velocity.quad_type_vp must be 'simpson', 'trapezoidal', or 'midpoint'")

    length_mu = float(config.length_mu if config.length_mu is not None else config.mu_max)
    if config.grid_type_mu == "gauss-laguerre":
        mu, mu_weights = gauss_laguerre_grid(config.n_mu, length_mu)
    elif config.grid_type_mu == "uniform":
        mu = staggered_linspace(0.0, length_mu, config.n_mu)
        mu_weights = midpoint_weights(mu)
    elif config.grid_type_mu == "quadratic":
        sqrt_mu = staggered_linspace(0.0, np.sqrt(length_mu), config.n_mu)
        mu = sqrt_mu**2
        mu_weights = 2.0 * np.sqrt(mu) * (sqrt_mu[1] - sqrt_mu[0]) if config.n_mu > 1 else np.ones(1)
    else:
        raise ValueError("velocity.grid_type_mu must be 'gauss-laguerre', 'uniform', or 'quadratic'")

    return VelocityGrid(
        vp=vp,
        vp_weights=vp_weights,
        mu=mu,
        mu_weights=mu_weights,
    )


def build_phi_grid(config: PhiGridConfig) -> PhiGrid:
    if config.n_phi < 1:
        raise ValueError("n_phi must be positive")
    phi = np.linspace(0.0, config.phi_max, config.n_phi, endpoint=False, dtype=np.float64)
    weights = np.full(config.n_phi, config.phi_max / config.n_phi, dtype=np.float64)
    return PhiGrid(phi=phi, weights=weights)
