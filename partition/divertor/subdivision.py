"""Divertor local-width endpoint stepping."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..ring.curve import arclength_parameters_at_fractions


def gradual_step_breaks(
    curve_a,
    curve_b,
    *,
    n_segments: int | None = None,
    endpoint_at: str,
    center_edge_first_layer_arclength: float,
    min_segments: int = 2,
    max_segments: int = 64,
    n_grid: int = 4001,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Place divertor breaks with a smooth step-size transition.

    The first step (nearest the divertor tip) has size equal to the local
    channel width at the tip; the last step (nearest the X-point) has size
    ``center_edge_first_layer_arclength`` (i.e. the same length the
    center-quad-edge first layer reserves on the central side); the middle
    steps interpolate linearly between those two extremes and are uniformly
    rescaled so the total matches the channel arclength.

    When ``n_segments`` is ``None`` the count is chosen automatically from
    ``round(2 * L / (w_tip + w_xp))`` (the closed-form value for which the
    linear step-size ramp covers the channel arclength exactly), clipped to
    ``[min_segments, max_segments]``.
    """

    if endpoint_at not in {"start", "end"}:
        raise ValueError("endpoint_at must be 'start' or 'end'")
    if n_segments is not None and n_segments < 1:
        raise ValueError("n_segments must be >= 1 when supplied")
    if center_edge_first_layer_arclength <= 0.0:
        raise ValueError("center_edge_first_layer_arclength must be positive")
    if min_segments < 1 or max_segments < min_segments:
        raise ValueError("invalid segment bounds")

    endpoint_fraction = np.linspace(0.0, 1.0, n_grid)
    start_to_end_fraction = endpoint_fraction if endpoint_at == "start" else 1.0 - endpoint_fraction
    params_a, length_a = arclength_parameters_at_fractions(curve_a, start_to_end_fraction, n_grid=n_grid)
    params_b, length_b = arclength_parameters_at_fractions(curve_b, start_to_end_fraction, n_grid=n_grid)
    points_a = curve_a(params_a)
    points_b = curve_b(params_b)
    widths = np.linalg.norm(points_a - points_b, axis=1)
    ds = 0.5 * (
        np.linalg.norm(np.diff(points_a, axis=0), axis=1)
        + np.linalg.norm(np.diff(points_b, axis=0), axis=1)
    )
    distance = np.r_[0.0, np.cumsum(ds)]
    L_total = float(distance[-1])
    if L_total <= 0.0:
        raise RuntimeError("degenerate divertor channel: zero arclength")
    w_tip = max(float(widths[0]), 1.0e-12)
    w_xp = max(float(center_edge_first_layer_arclength), 1.0e-12)

    n_segments_auto = n_segments is None
    if n_segments_auto:
        natural_n = int(round(2.0 * L_total / (w_tip + w_xp)))
        n_segments = int(np.clip(natural_n, min_segments, max_segments))

    if n_segments == 1:
        step_sizes = [L_total]
        fallback = False
    elif n_segments == 2:
        target_sum = w_tip + w_xp
        if target_sum <= 0.0:
            step_sizes = [0.5 * L_total, 0.5 * L_total]
        else:
            step_sizes = [L_total * w_tip / target_sum, L_total * w_xp / target_sum]
        fallback = False
    else:
        # Ideal linear interpolation s_k = w_tip + (k/(N-1)) * (w_xp - w_tip), k=0..N-1.
        ideal = [w_tip + (k / (n_segments - 1)) * (w_xp - w_tip) for k in range(n_segments)]
        middle_ideal_sum = float(sum(ideal[1:-1]))
        required_middle = L_total - w_tip - w_xp
        if required_middle > 0.0 and middle_ideal_sum > 0.0:
            alpha = required_middle / middle_ideal_sum
            step_sizes = [w_tip] + [ideal[k] * alpha for k in range(1, n_segments - 1)] + [w_xp]
            fallback = False
        else:
            # w_tip + w_xp >= L_total: cannot honor both endpoints exactly.  Fall
            # back to uniform scaling so the partition still covers the channel.
            scale = L_total / float(sum(ideal))
            step_sizes = [s * scale for s in ideal]
            fallback = True

    break_distances = np.r_[0.0, np.cumsum(step_sizes)]
    break_distances[-1] = L_total
    break_start_to_end_fraction = np.interp(break_distances, distance, start_to_end_fraction)
    if endpoint_at == "end":
        break_start_to_end_fraction = break_start_to_end_fraction[::-1]
    break_a, _ = arclength_parameters_at_fractions(curve_a, break_start_to_end_fraction, n_grid=n_grid)
    break_b, _ = arclength_parameters_at_fractions(curve_b, break_start_to_end_fraction, n_grid=n_grid)

    metadata = {
        "method": "gradual_step_tip_to_xpoint",
        "endpoint_at": endpoint_at,
        "n_segments": int(n_segments),
        "n_segments_auto": bool(n_segments_auto),
        "min_segments": int(min_segments),
        "max_segments": int(max_segments),
        "channel_arclength": float(L_total),
        "tip_local_width": float(w_tip),
        "center_first_layer_arclength": float(w_xp),
        "step_sizes": [float(s) for s in step_sizes],
        "break_distances_from_tip": break_distances.tolist(),
        "fallback_to_uniform_scaling": bool(fallback),
        "curve_a_arclength": float(length_a),
        "curve_b_arclength": float(length_b),
    }
    return break_a, break_b, metadata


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
