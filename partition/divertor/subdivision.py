"""Divertor local-width endpoint stepping."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..ring.curve import arclength_parameters_at_fractions

def width_guided_breaks_from_endpoint(
    curve_a,
    curve_b,
    *,
    endpoint_at: str,
    target_step_width_fraction: float = 1.0,
    reserved_opposite_end_arclength: float | None = None,
    min_segments: int = 1,
    max_segments: int = 64,
    n_grid: int = 4001,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Choose breaks by walking from a divertor endpoint with local-width steps.

    The first step uses the endpoint cap width.  Each subsequent step uses the
    width measured at the current step point, so widening divertor sections
    naturally receive larger downstream spacing.
    """

    if endpoint_at not in {"start", "end"}:
        raise ValueError("endpoint_at must be 'start' or 'end'")
    if target_step_width_fraction <= 0.0:
        raise ValueError("target_step_width_fraction must be positive")
    if min_segments < 1 or max_segments < min_segments:
        raise ValueError("invalid segment bounds")

    endpoint_fraction = np.linspace(0.0, 1.0, n_grid)
    start_to_end_fraction = endpoint_fraction if endpoint_at == "start" else 1.0 - endpoint_fraction
    params_a_endpoint, length_a = arclength_parameters_at_fractions(curve_a, start_to_end_fraction, n_grid=n_grid)
    params_b_endpoint, length_b = arclength_parameters_at_fractions(curve_b, start_to_end_fraction, n_grid=n_grid)
    points_a = curve_a(params_a_endpoint)
    points_b = curve_b(params_b_endpoint)
    widths = np.linalg.norm(points_a - points_b, axis=1)
    ds = 0.5 * (
        np.linalg.norm(np.diff(points_a, axis=0), axis=1)
        + np.linalg.norm(np.diff(points_b, axis=0), axis=1)
    )
    distance = np.r_[0.0, np.cumsum(ds)]
    total_distance = float(distance[-1])
    reserved_opposite = 0.0 if reserved_opposite_end_arclength is None else max(0.0, float(reserved_opposite_end_arclength))
    walk_limit = max(0.0, total_distance - reserved_opposite)
    endpoint_width = max(float(widths[0]), 1.0e-10)
    break_distances = [0.0]
    while break_distances[-1] < walk_limit - 1.0e-12 and len(break_distances) <= max_segments:
        width_here = max(float(np.interp(break_distances[-1], distance, widths)), 1.0e-10)
        proposed = break_distances[-1] + target_step_width_fraction * width_here
        if proposed >= walk_limit - 1.0e-12:
            if walk_limit > break_distances[-1] + 1.0e-12:
                break_distances.append(walk_limit)
            break
        break_distances.append(proposed)
    if total_distance > break_distances[-1] + 1.0e-12:
        break_distances.append(total_distance)
    if reserved_opposite_end_arclength is None and len(break_distances) - 1 < min_segments:
        break_distances = np.linspace(0.0, total_distance, min_segments + 1).tolist()
    elif len(break_distances) - 1 > max_segments:
        break_distances = np.linspace(0.0, total_distance, max_segments + 1).tolist()
    break_distances_array = np.asarray(break_distances, dtype=float)
    estimated_segments = float(len(break_distances_array) - 1)
    n_segments = int(len(break_distances_array) - 1)
    break_start_to_end_fraction = np.interp(break_distances_array, distance, start_to_end_fraction)
    if endpoint_at == "end":
        break_start_to_end_fraction = break_start_to_end_fraction[::-1]
    break_a, _ = arclength_parameters_at_fractions(curve_a, break_start_to_end_fraction, n_grid=n_grid)
    break_b, _ = arclength_parameters_at_fractions(curve_b, break_start_to_end_fraction, n_grid=n_grid)
    break_widths = np.linalg.norm(curve_a(break_a) - curve_b(break_b), axis=1)
    break_widths_from_endpoint = np.interp(break_distances_array, distance, widths)
    metadata = {
        "method": "local_width_guided_from_divertor_endpoint",
        "endpoint_at": endpoint_at,
        "target_step_width_fraction": float(target_step_width_fraction),
        "first_target_step": float(target_step_width_fraction * endpoint_width),
        "reserved_opposite_end_arclength": None if reserved_opposite_end_arclength is None else float(reserved_opposite_end_arclength),
        "walk_limit_before_reserved_opposite_end": float(walk_limit),
        "estimated_segments": estimated_segments,
        "n_segments": int(n_segments),
        "min_segments": int(min_segments),
        "max_segments": int(max_segments),
        "curve_a_arclength": float(length_a),
        "curve_b_arclength": float(length_b),
        "width_min": float(np.min(widths)),
        "width_max": float(np.max(widths)),
        "width_at_endpoint": float(widths[0]),
        "width_at_opposite_end": float(widths[-1]),
        "break_distances_from_endpoint": break_distances_array,
        "break_widths_from_endpoint": break_widths_from_endpoint,
        "break_start_to_end_fractions": break_start_to_end_fraction,
        "break_widths": break_widths,
    }
    return break_a, break_b, metadata
