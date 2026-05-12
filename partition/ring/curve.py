"""Shared curve and cut geometry helpers for partitioning."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import brentq, minimize_scalar

def unwrap_parameter_near(u: float, reference: float) -> float:
    value = float(u)
    reference = float(reference)
    while value - reference > 0.5:
        value -= 1.0
    while value - reference < -0.5:
        value += 1.0
    return value

def wrap_parameter(u):
    values = np.asarray(u, dtype=float)
    wrapped = values.copy()
    mask = (wrapped < 0.0) | (wrapped > 1.0)
    wrapped = np.where(mask, np.mod(wrapped, 1.0), wrapped)
    if np.isscalar(u):
        return float(wrapped)
    return wrapped

def curve_value(curve, u):
    return curve(wrap_parameter(u))

def curve_derivative_value(curve, u):
    return curve.derivative(1)(wrap_parameter(u))

def curve_sample(curve, u0: float, u1: float, n: int = 500) -> np.ndarray:
    return curve_value(curve, np.linspace(u0, u1, n))

def patch_polygon(l5, l7, s0: float, s1: float, t0: float, t1: float) -> np.ndarray:
    return np.vstack([
        curve_sample(l5, s0, s1, 300),
        np.linspace(curve_value(l5, s1), curve_value(l7, t1), 80)[1:],
        curve_sample(l7, t1, t0, 300)[1:],
        np.linspace(curve_value(l7, t0), curve_value(l5, s0), 80)[1:],
    ])

def unit_vector(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1.0e-14:
        raise ValueError("zero-length vector")
    return np.asarray(vector, dtype=float) / norm

def rotate_vector(vector: np.ndarray, theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([c * vector[0] - s * vector[1], s * vector[0] + c * vector[1]], dtype=float)

def line_cross_residual(point: np.ndarray, midpoint: np.ndarray, direction: np.ndarray) -> float:
    delta = np.asarray(point, dtype=float) - np.asarray(midpoint, dtype=float)
    return float(delta[0] * direction[1] - delta[1] * direction[0])

def tangent_abs_dot(curve, u: float, direction: np.ndarray) -> float:
    tangent = unit_vector(np.asarray(curve.derivative(1)(float(u)), dtype=float))
    return float(abs(np.dot(unit_vector(direction), tangent)))

def cut_orthogonality(l5, l7, s: float, t: float) -> tuple[float, float]:
    start = np.asarray(curve_value(l5, float(s)), dtype=float)
    end = np.asarray(curve_value(l7, float(t)), dtype=float)
    direction = end - start
    direction /= np.linalg.norm(direction)
    tangent_l5 = np.asarray(curve_derivative_value(l5, float(s)), dtype=float)
    tangent_l7 = np.asarray(curve_derivative_value(l7, float(t)), dtype=float)
    tangent_l5 /= np.linalg.norm(tangent_l5)
    tangent_l7 /= np.linalg.norm(tangent_l7)
    return float(abs(np.dot(direction, tangent_l5))), float(abs(np.dot(direction, tangent_l7)))

def intersect_curve_with_rotated_line(curve, midpoint: np.ndarray, direction: np.ndarray, seed: float, low: float, high: float) -> dict[str, Any]:
    """Find the curve parameter nearest seed whose point lies on the rotated line."""
    low, high = float(max(0.0, low)), float(min(1.0, high))
    if high <= low:
        low, high = 0.0, 1.0

    def residual(u: float) -> float:
        return line_cross_residual(np.asarray(curve(float(u)), dtype=float), midpoint, direction)

    grid = np.linspace(low, high, 301)
    values = np.array([residual(u) for u in grid])
    brackets = []
    for i in range(grid.size - 1):
        if abs(values[i]) < 1.0e-13:
            brackets.append((grid[i], grid[i]))
        elif values[i] * values[i + 1] < 0.0:
            brackets.append((grid[i], grid[i + 1]))
    if abs(values[-1]) < 1.0e-13:
        brackets.append((grid[-1], grid[-1]))

    if brackets:
        roots = []
        for lo, hi in brackets:
            if lo == hi:
                roots.append(float(lo))
            else:
                roots.append(float(brentq(residual, lo, hi, xtol=1.0e-13, rtol=1.0e-13, maxiter=100)))
        reference_point = np.asarray(curve(float(seed)), dtype=float)
        u = min(
            roots,
            key=lambda value: float(np.linalg.norm(np.asarray(curve(float(value)), dtype=float) - reference_point)),
        )
    else:
        result = minimize_scalar(lambda u: residual(float(u)) ** 2, bounds=(low, high), method="bounded", options={"xatol": 1.0e-13})
        u = float(result.x)
    point = np.asarray(curve(float(u)), dtype=float)
    return {"u": float(u), "xy": point, "residual": abs(residual(u))}

def intersect_curve_with_line_near_point(
    curve,
    point_on_line: np.ndarray,
    direction: np.ndarray,
    reference_point: np.ndarray,
    *,
    low: float = 0.0,
    high: float = 1.0,
) -> dict[str, Any]:
    """Intersect a line with a curve and choose the root nearest a physical reference point."""

    point_on_line = np.asarray(point_on_line, dtype=float)
    direction = unit_vector(np.asarray(direction, dtype=float))
    reference_point = np.asarray(reference_point, dtype=float)

    def residual(u: float) -> float:
        return line_cross_residual(np.asarray(curve(float(u)), dtype=float), point_on_line, direction)

    grid = np.linspace(float(low), float(high), 901)
    values = np.array([residual(u) for u in grid])
    roots = []
    for i in range(grid.size - 1):
        if abs(values[i]) < 1.0e-13:
            roots.append(float(grid[i]))
        elif values[i] * values[i + 1] < 0.0:
            roots.append(float(brentq(residual, float(grid[i]), float(grid[i + 1]), xtol=1.0e-13, rtol=1.0e-13, maxiter=100)))
    if abs(values[-1]) < 1.0e-13:
        roots.append(float(grid[-1]))
    if roots:
        u = min(roots, key=lambda value: float(np.linalg.norm(np.asarray(curve(float(value)), dtype=float) - reference_point)))
    else:
        result = minimize_scalar(
            lambda u: residual(float(u)) ** 2 + 1.0e-6 * np.linalg.norm(np.asarray(curve(float(u)), dtype=float) - reference_point) ** 2,
            bounds=(float(low), float(high)),
            method="bounded",
            options={"xatol": 1.0e-13},
        )
        u = float(result.x)
    point = np.asarray(curve(float(u)), dtype=float)
    return {"u": float(u), "xy": point, "residual": abs(residual(u))}

def arclength_parameters_at_fractions(curve, fractions: np.ndarray, n_grid: int = 10001) -> tuple[np.ndarray, float]:
    fractions = np.asarray(fractions, dtype=float)
    if np.any(fractions < -1.0e-12) or np.any(fractions > 1.0 + 1.0e-12):
        raise ValueError("arclength fractions must be in [0, 1]")
    u = np.linspace(0.0, 1.0, n_grid)
    points = curve(u)
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.interp(np.clip(fractions, 0.0, 1.0) * length[-1], length, u), float(length[-1])

def arclength_parameters_at_distances(curve, distances: np.ndarray, n_grid: int = 10001) -> tuple[np.ndarray, float]:
    distances = np.asarray(distances, dtype=float)
    u = np.linspace(0.0, 1.0, n_grid)
    points = curve(u)
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    total = float(length[-1])
    if np.any(distances < -1.0e-12) or np.any(distances > total + 1.0e-12):
        raise ValueError("arclength distances must lie inside the curve arclength interval")
    return np.interp(np.clip(distances, 0.0, total), length, u), total

def curve_arclength(curve, n_grid: int = 10001) -> float:
    _, total = arclength_parameters_at_distances(curve, np.asarray([0.0]), n_grid=n_grid)
    return total

def arclength_distances_at_parameters(curve, parameters: np.ndarray, n_grid: int = 10001) -> tuple[np.ndarray, float]:
    parameters = np.asarray(parameters, dtype=float)
    u = np.linspace(0.0, 1.0, n_grid)
    points = curve(u)
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.interp(np.clip(parameters, 0.0, 1.0), u, length), float(length[-1])

def arclength_breaks(curve, n_segments: int, n_grid: int = 10001):
    u = np.linspace(0.0, 1.0, n_grid)
    points = curve(u)
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.interp(np.linspace(0.0, length[-1], n_segments + 1), length, u), float(length[-1])

def recompute_cut_metrics(curve_a, curve_b, a_values: np.ndarray, b_values: np.ndarray) -> list[dict[str, Any]]:
    metrics = []
    for i in range(a_values.size):
        dot_a, dot_b = cut_orthogonality(curve_a, curve_b, float(a_values[i]), float(b_values[i]))
        metrics.append(
            {
                "cut": i,
                "a_parameter": float(a_values[i]),
                "b_parameter": float(b_values[i]),
                "abs_dot_a": dot_a,
                "abs_dot_b": dot_b,
                "start": np.asarray(curve_a(float(a_values[i])), dtype=float),
                "end": np.asarray(curve_b(float(b_values[i])), dtype=float),
            }
        )
    return metrics
