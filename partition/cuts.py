"""Cut construction and orthogonality helpers for ring/divertor partitions."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

from .ring.curve import (
    arclength_breaks,
    arclength_distances_at_parameters,
    arclength_parameters_at_distances,
    cut_orthogonality,
    intersect_curve_with_line_near_point,
    intersect_curve_with_rotated_line,
    tangent_abs_dot,
    unit_vector,
    rotate_vector,
    unwrap_parameter_near,
    curve_value,
    recompute_cut_metrics,
)

DEFAULT_CENTER_EDGE_FIRST_LAYER_FRACTION = 0.25

def optimize_cut_direction_by_midpoint_rotation(curve_a, curve_b, u_a: float, u_b: float) -> dict[str, Any]:
    """Rotate the existing cut around its midpoint to improve orthogonality."""
    start = np.asarray(curve_a(float(u_a)), dtype=float)
    end = np.asarray(curve_b(float(u_b)), dtype=float)
    midpoint = 0.5 * (start + end)
    initial_direction = unit_vector(end - start)
    tangent_a = unit_vector(np.asarray(curve_a.derivative(1)(float(u_a)), dtype=float))
    tangent_b = unit_vector(np.asarray(curve_b.derivative(1)(float(u_b)), dtype=float))

    def objective(theta: float) -> float:
        direction = rotate_vector(initial_direction, float(theta))
        return float(np.dot(direction, tangent_a) ** 2 + np.dot(direction, tangent_b) ** 2)

    theta_grid = np.linspace(-np.pi, np.pi, 721)
    values = np.array([objective(theta) for theta in theta_grid])
    seed = float(theta_grid[int(np.argmin(values))])
    lo = max(-np.pi, seed - np.pi / 24.0)
    hi = min(np.pi, seed + np.pi / 24.0)
    result = minimize_scalar(objective, bounds=(lo, hi), method="bounded", options={"xatol": 1.0e-12})
    theta = float(result.x if result.success else seed)
    direction = unit_vector(rotate_vector(initial_direction, theta))
    return {
        "u_a_initial": float(u_a),
        "u_b_initial": float(u_b),
        "start_initial": start,
        "end_initial": end,
        "midpoint": midpoint,
        "initial_direction": initial_direction,
        "direction": direction,
        "theta": theta,
        "rotation_degrees": float(np.degrees(theta)),
        "initial_abs_dot_a": tangent_abs_dot(curve_a, u_a, initial_direction),
        "initial_abs_dot_b": tangent_abs_dot(curve_b, u_b, initial_direction),
        "rotated_abs_dot_a": tangent_abs_dot(curve_a, u_a, direction),
        "rotated_abs_dot_b": tangent_abs_dot(curve_b, u_b, direction),
        "objective_initial": objective(0.0),
        "objective_rotated": objective(theta),
    }

def first_layer_redistributed_distances(
    original: np.ndarray,
    total: float,
    *,
    target_start: float | None,
    target_end: float | None,
) -> np.ndarray:
    """Redistribute cuts after reserving first-layer center-quad intervals."""

    distances = np.asarray(original, dtype=float).copy()
    n_segments = distances.size - 1
    out = distances.copy()
    out[0] = 0.0
    out[-1] = total
    start = 0.0 if target_start is None else float(target_start)
    end = total if target_end is None else total - float(target_end)
    if start >= end:
        raise ValueError(f"first-layer intervals overlap: start={start:.6e}, end={end:.6e}, total={total:.6e}")

    if target_start is not None:
        out[1] = start
    if target_end is not None:
        out[-2] = end

    if target_start is not None and target_end is not None:
        interior = range(2, n_segments - 1)
        denom = max(float(distances[-2] - distances[1]), 1.0e-300)
        for i in interior:
            rel = float(np.clip((distances[i] - distances[1]) / denom, 0.0, 1.0))
            out[i] = start + rel * (end - start)
    elif target_start is not None:
        interior = range(2, n_segments)
        denom = max(float(total - distances[1]), 1.0e-300)
        for i in interior:
            rel = float(np.clip((distances[i] - distances[1]) / denom, 0.0, 1.0))
            out[i] = start + rel * (total - start)
    elif target_end is not None:
        interior = range(1, n_segments - 1)
        denom = max(float(distances[-2]), 1.0e-300)
        for i in interior:
            rel = float(np.clip(distances[i] / denom, 0.0, 1.0))
            out[i] = rel * end
    return out

def impose_endpoint_first_layer_arclength(
    curve_a,
    curve_b,
    initial_a: np.ndarray,
    initial_b: np.ndarray,
    *,
    start_edge_length: float | None = None,
    end_edge_length: float | None = None,
    center_edge_first_layer_fraction: float = DEFAULT_CENTER_EDGE_FIRST_LAYER_FRACTION,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], set[int]]:
    """Seed first-layer cuts from center-quad edge lengths.

    For each supplied center-quad edge length, the adjacent first cut is placed
    at a fixed fraction of that length along both neighboring boundary curves.  The returned
    indices are informational; callers may still pass them through the usual
    midpoint-rotation optimization.
    """

    if center_edge_first_layer_fraction <= 0.0:
        raise ValueError("center_edge_first_layer_fraction must be positive")
    constrained_a = np.asarray(initial_a, dtype=float).copy()
    constrained_b = np.asarray(initial_b, dtype=float).copy()
    original_a, length_a = arclength_distances_at_parameters(curve_a, constrained_a)
    original_b, length_b = arclength_distances_at_parameters(curve_b, constrained_b)
    target_start = None if start_edge_length is None else center_edge_first_layer_fraction * float(start_edge_length)
    target_end = None if end_edge_length is None else center_edge_first_layer_fraction * float(end_edge_length)
    if initial_a.size < 3 or initial_b.size < 3:
        raise ValueError("at least two quads are needed for fixed first-layer arclength constraints")
    if target_start is not None and target_end is not None and target_start + target_end >= min(length_a, length_b):
        raise ValueError(
            "center-quad first-layer constraints overlap: "
            f"target_start={target_start:.6e}, target_end={target_end:.6e}, "
            f"length_a={length_a:.6e}, length_b={length_b:.6e}"
        )
    redistributed_a = first_layer_redistributed_distances(
        original_a,
        length_a,
        target_start=target_start,
        target_end=target_end,
    )
    redistributed_b = first_layer_redistributed_distances(
        original_b,
        length_b,
        target_start=target_start,
        target_end=target_end,
    )
    constrained_a, _ = arclength_parameters_at_distances(curve_a, redistributed_a)
    constrained_b, _ = arclength_parameters_at_distances(curve_b, redistributed_b)
    seed_indices: set[int] = set()
    start_parameters = None
    end_parameters = None
    if target_start is not None:
        seed_indices.add(1)
        start_parameters = [float(constrained_a[1]), float(constrained_b[1])]
    if target_end is not None:
        seed_indices.add(int(initial_a.size - 2))
        end_parameters = [float(constrained_a[-2]), float(constrained_b[-2])]
    metadata = {
        "enabled": True,
        "rule": "first layer adjacent to each supplied center-quad edge is seeded at a fixed fraction of that center-edge arclength",
        "center_edge_first_layer_fraction": float(center_edge_first_layer_fraction),
        "start_edge_length": None if start_edge_length is None else float(start_edge_length),
        "end_edge_length": None if end_edge_length is None else float(end_edge_length),
        "target_start_arclength": target_start,
        "target_end_arclength": target_end,
        "curve_a_arclength": length_a,
        "curve_b_arclength": length_b,
        "seed_cut_indices": sorted(seed_indices),
        "start_parameters": start_parameters,
        "end_parameters": end_parameters,
        "redistribution": {
            "meaning": "remaining cut seeds are redistributed only on the arclength interval outside the reserved first-layer pieces",
            "a_distances": redistributed_a,
            "b_distances": redistributed_b,
        },
    }
    return constrained_a, constrained_b, metadata, seed_indices

def midpoint_rotated_breaks_from_first_layer(
    curve_a,
    curve_b,
    n_segments: int,
    *,
    initial_a: np.ndarray | None = None,
    initial_b: np.ndarray | None = None,
    initial_metadata: dict[str, Any] | None = None,
    start_edge_length: float | None = None,
    end_edge_length: float | None = None,
    center_edge_first_layer_fraction: float = DEFAULT_CENTER_EDGE_FIRST_LAYER_FRACTION,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Reserve center-adjacent first layers, then distribute remaining cuts.

    The first-layer boundary cuts are first seeded at a fixed fraction of the relevant
    center-quad edge arclength and optimized for orthogonality.  The remaining
    cuts are then redistributed only in the arclength interval outside those
    optimized first-layer boundaries.
    """

    if initial_a is None:
        initial_a, _ = arclength_breaks(curve_a, n_segments)
    if initial_b is None:
        initial_b, _ = arclength_breaks(curve_b, n_segments)
    initial_a = np.asarray(initial_a, dtype=float)
    initial_b = np.asarray(initial_b, dtype=float)
    seeded_a, seeded_b, first_layer_metadata, seed_indices = impose_endpoint_first_layer_arclength(
        curve_a,
        curve_b,
        initial_a,
        initial_b,
        start_edge_length=start_edge_length,
        end_edge_length=end_edge_length,
        center_edge_first_layer_fraction=center_edge_first_layer_fraction,
    )
    fixed_except_seeds = set(range(1, n_segments)) - seed_indices
    seed_a, seed_b, seed_optimization = midpoint_rotated_breaks(
        curve_a,
        curve_b,
        n_segments,
        initial_a=seeded_a,
        initial_b=seeded_b,
        initial_metadata={
            **(initial_metadata or {"method": "equal_arclength"}),
            "stage": "first_layer_boundary_seed_orthogonality",
            "first_layer_center_quad_half_edge_constraint": first_layer_metadata,
        },
        fixed_interior_indices=fixed_except_seeds,
    )
    seed_dist_a, length_a = arclength_distances_at_parameters(curve_a, seed_a)
    seed_dist_b, length_b = arclength_distances_at_parameters(curve_b, seed_b)
    original_dist_a, _ = arclength_distances_at_parameters(curve_a, seeded_a)
    original_dist_b, _ = arclength_distances_at_parameters(curve_b, seeded_b)
    start_a = float(seed_dist_a[1]) if 1 in seed_indices else None
    start_b = float(seed_dist_b[1]) if 1 in seed_indices else None
    end_a = float(length_a - seed_dist_a[-2]) if (n_segments - 1) in seed_indices else None
    end_b = float(length_b - seed_dist_b[-2]) if (n_segments - 1) in seed_indices else None
    redistributed_a = first_layer_redistributed_distances(original_dist_a, length_a, target_start=start_a, target_end=end_a)
    redistributed_b = first_layer_redistributed_distances(original_dist_b, length_b, target_start=start_b, target_end=end_b)
    redistributed_params_a, _ = arclength_parameters_at_distances(curve_a, redistributed_a)
    redistributed_params_b, _ = arclength_parameters_at_distances(curve_b, redistributed_b)
    final_metadata = {
        **(initial_metadata or {"method": "equal_arclength"}),
        "method": "first_layer_boundary_optimized_then_remaining_cuts_redistributed",
        "first_layer_center_quad_half_edge_constraint": first_layer_metadata,
        "first_layer_seed_indices_participate_in_orthogonality_optimization": sorted(seed_indices),
        "first_layer_seed_optimization": seed_optimization,
        "redistribution_after_seed_optimization": {
            "a_distances": redistributed_a,
            "b_distances": redistributed_b,
            "a_reserved_start": start_a,
            "b_reserved_start": start_b,
            "a_reserved_end": end_a,
            "b_reserved_end": end_b,
        },
    }
    return midpoint_rotated_breaks(
        curve_a,
        curve_b,
        n_segments,
        initial_a=redistributed_params_a,
        initial_b=redistributed_params_b,
        initial_metadata=final_metadata,
        fixed_interior_indices=seed_indices,
    )

def inner_normal_breaks_from_first_layer(
    curve_a,
    curve_b,
    n_segments: int,
    *,
    initial_a: np.ndarray | None = None,
    initial_b: np.ndarray | None = None,
    initial_metadata: dict[str, Any] | None = None,
    start_edge_length: float | None = None,
    end_edge_length: float | None = None,
    center_edge_first_layer_fraction: float = DEFAULT_CENTER_EDGE_FIRST_LAYER_FRACTION,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Build ring cuts by projecting inner-boundary normals to the outer curve.

    ``curve_a`` is the outer ring boundary and ``curve_b`` is the inner ring
    boundary.  This deliberately avoids the midpoint-rotation optimizer: each
    interior cut is anchored on the inner boundary and is exactly normal to the
    inner tangent before intersecting the outer boundary.
    """

    if initial_a is None:
        initial_a, length_a = arclength_breaks(curve_a, n_segments)
    else:
        initial_a = np.asarray(initial_a, dtype=float)
        _, length_a = arclength_breaks(curve_a, n_segments)
    if initial_b is None:
        initial_b, length_b = arclength_breaks(curve_b, n_segments)
    else:
        initial_b = np.asarray(initial_b, dtype=float)
        _, length_b = arclength_breaks(curve_b, n_segments)
    if initial_a.size != n_segments + 1 or initial_b.size != n_segments + 1:
        raise ValueError("initial break arrays must have n_segments + 1 entries")

    outer_distances, length_a = arclength_distances_at_parameters(curve_a, initial_a)
    inner_distances, length_b = arclength_distances_at_parameters(curve_b, initial_b)
    first_layer_metadata = {"enabled": False}
    if center_edge_first_layer_fraction <= 0.0:
        raise ValueError("center_edge_first_layer_fraction must be positive")
    target_start = None if start_edge_length is None else center_edge_first_layer_fraction * float(start_edge_length)
    target_end = None if end_edge_length is None else center_edge_first_layer_fraction * float(end_edge_length)
    seed_indices: set[int] = set()
    if target_start is not None or target_end is not None:
        redistributed_outer = first_layer_redistributed_distances(
            outer_distances,
            length_a,
            target_start=target_start,
            target_end=target_end,
        )
        redistributed_inner = first_layer_redistributed_distances(
            inner_distances,
            length_b,
            target_start=target_start,
            target_end=target_end,
        )
        final_a, _ = arclength_parameters_at_distances(curve_a, redistributed_outer)
        final_b, _ = arclength_parameters_at_distances(curve_b, redistributed_inner)
        if target_start is not None:
            seed_indices.add(1)
        if target_end is not None:
            seed_indices.add(n_segments - 1)
        first_layer_metadata = {
            "enabled": True,
            "rule": "inner ring first layer is seeded at a fixed fraction of the neighboring center-edge arclength",
            "center_edge_first_layer_fraction": float(center_edge_first_layer_fraction),
            "start_edge_length": None if start_edge_length is None else float(start_edge_length),
            "end_edge_length": None if end_edge_length is None else float(end_edge_length),
            "target_start_arclength": target_start,
            "target_end_arclength": target_end,
            "curve_a_arclength": length_a,
            "curve_b_arclength": length_b,
            "seed_cut_indices": sorted(seed_indices),
            "redistribution": {
                "a_distances": redistributed_outer,
                "b_distances": redistributed_inner,
                "meaning": "inner-boundary cut anchors after reserving center-adjacent first-layer pieces",
            },
        }
    else:
        final_a = initial_a.copy()
        final_b = initial_b.copy()
        redistributed_outer = outer_distances
        redistributed_inner = inner_distances

    bracket_a = final_a.copy()
    intersections = []
    for i in range(1, n_segments):
        if i in seed_indices:
            intersections.append({"cut": i, "fixed": True, "reason": "center_edge_first_layer_fraction_constraint"})
            continue
        anchor = np.asarray(curve_b(float(final_b[i])), dtype=float)
        tangent = unit_vector(np.asarray(curve_b.derivative(1)(float(final_b[i])), dtype=float))
        normal = np.array([-tangent[1], tangent[0]], dtype=float)
        a_low = float(0.5 * (bracket_a[i - 1] + bracket_a[i]))
        a_high = float(0.5 * (bracket_a[i] + bracket_a[i + 1]))
        hit = intersect_curve_with_line_near_point(
            curve_a,
            anchor,
            normal,
            np.asarray(curve_a(float(bracket_a[i])), dtype=float),
            low=a_low,
            high=a_high,
        )
        final_a[i] = hit["u"]
        intersections.append(
            {
                "cut": i,
                "inner_parameter": float(final_b[i]),
                "outer": hit,
                "inner_anchor": anchor,
                "inner_normal": normal,
                "abs_dot_inner": tangent_abs_dot(curve_b, float(final_b[i]), normal),
                "abs_dot_outer": tangent_abs_dot(curve_a, float(final_a[i]), normal),
            }
        )

    metrics = []
    for i in range(n_segments + 1):
        dot_a, dot_b = cut_orthogonality(curve_a, curve_b, float(final_a[i]), float(final_b[i]))
        metrics.append(
            {
                "cut": i,
                "a_parameter": float(final_a[i]),
                "b_parameter": float(final_b[i]),
                "abs_dot_a": dot_a,
                "abs_dot_b": dot_b,
                "start": np.asarray(curve_a(float(final_a[i])), dtype=float),
                "end": np.asarray(curve_b(float(final_b[i])), dtype=float),
            }
        )

    metadata = {
        "method": "inner_normal_projection_no_midpoint_rotation",
        "a_arclength": length_a,
        "b_arclength": length_b,
        "initialization": {
            **(initial_metadata or {"method": "equal_arclength"}),
            "first_layer_center_quad_half_edge_constraint": first_layer_metadata,
        },
        "initial_a": initial_a,
        "initial_b": initial_b,
        "final_a": final_a,
        "final_b": final_b,
        "outer_anchor_distances": redistributed_outer,
        "inner_anchor_distances": redistributed_inner,
        "fixed_interior_indices": sorted(int(i) for i in seed_indices),
        "rotations": [],
        "intersections": intersections,
        "max_line_intersection_residual": max([entry["outer"]["residual"] for entry in intersections if "outer" in entry] + [0.0]),
        "cuts": metrics,
    }
    return final_a, final_b, metadata

def project_outer_breaks_to_inner_normals(
    curve_a,
    curve_b,
    a_values: np.ndarray,
    b_values: np.ndarray,
    *,
    fixed_indices: set[int] | list[int] | tuple[int, ...] | None = None,
    label: str = "ring_inner_normal_reprojection",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Re-project outer ring anchors along normals from fixed inner anchors.

    ``curve_a`` is the outer ring boundary and ``curve_b`` is the inner ring
    boundary.  This is intended as a final cleanup after any arclength-only
    smoothing: keep the inner-side anchor distribution and recover the ring
    cut orthogonality by moving only the outer-side parameter.
    """

    final_a = np.asarray(a_values, dtype=float).copy()
    final_b = np.asarray(b_values, dtype=float)
    if final_a.shape != final_b.shape:
        raise ValueError("ring break arrays must have matching shape")
    n_segments = int(final_a.size - 1)
    fixed = {0, n_segments}
    fixed.update(int(i) for i in (fixed_indices or []) if 0 <= int(i) <= n_segments)
    records = []
    failures = []
    for i in range(1, n_segments):
        if i in fixed:
            records.append({"cut": i, "fixed": True})
            continue
        anchor = np.asarray(curve_b(float(final_b[i])), dtype=float)
        tangent = unit_vector(np.asarray(curve_b.derivative(1)(float(final_b[i])), dtype=float))
        normal = np.array([-tangent[1], tangent[0]], dtype=float)
        old_point = np.asarray(curve_a(float(final_a[i])), dtype=float)
        try:
            hit = intersect_curve_with_line_near_point(curve_a, anchor, normal, old_point)
        except Exception as exc:  # pragma: no cover - retained for robust batch partitioning
            failures.append({"cut": i, "error": str(exc)})
            records.append({"cut": i, "failed": True, "error": str(exc)})
            continue
        old_a = float(final_a[i])
        final_a[i] = hit["u"]
        records.append(
            {
                "cut": i,
                "old_outer_parameter": old_a,
                "new_outer_parameter": float(final_a[i]),
                "inner_parameter": float(final_b[i]),
                "outer": hit,
                "inner_anchor": anchor,
                "inner_normal": normal,
                "outer_parameter_delta": float(final_a[i] - old_a),
                "abs_dot_inner": tangent_abs_dot(curve_b, float(final_b[i]), normal),
                "abs_dot_outer": tangent_abs_dot(curve_a, float(final_a[i]), normal),
            }
        )

    cut_metrics = []
    for i in range(n_segments + 1):
        dot_a, dot_b = cut_orthogonality(curve_a, curve_b, float(final_a[i]), float(final_b[i]))
        cut_metrics.append(
            {
                "cut": i,
                "a_parameter": float(final_a[i]),
                "b_parameter": float(final_b[i]),
                "abs_dot_a": dot_a,
                "abs_dot_b": dot_b,
            }
        )
    movable_records = [r for r in records if not r.get("fixed") and not r.get("failed")]
    return final_a, {
        "enabled": True,
        "label": label,
        "method": "project_outer_to_inner_normals",
        "success": not failures,
        "fixed_indices": sorted(fixed),
        "n_failures": len(failures),
        "failures": failures,
        "max_line_intersection_residual": max([r["outer"]["residual"] for r in movable_records] + [0.0]),
        "max_abs_dot_inner": max([r["abs_dot_inner"] for r in movable_records] + [0.0]),
        "max_abs_dot_outer": max([r["abs_dot_outer"] for r in movable_records] + [0.0]),
        "cuts": cut_metrics,
        "intersections": records,
    }

def midpoint_rotated_breaks(
    curve_a,
    curve_b,
    n_segments: int,
    *,
    initial_a: np.ndarray | None = None,
    initial_b: np.ndarray | None = None,
    initial_metadata: dict[str, Any] | None = None,
    fixed_interior_indices: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Step-by-step cut practice: equal arclength, rotate cut, intersect back."""
    if initial_a is None:
        initial_a, length_a = arclength_breaks(curve_a, n_segments)
    else:
        initial_a = np.asarray(initial_a, dtype=float)
        _, length_a = arclength_breaks(curve_a, n_segments)
    if initial_b is None:
        initial_b, length_b = arclength_breaks(curve_b, n_segments)
    else:
        initial_b = np.asarray(initial_b, dtype=float)
        _, length_b = arclength_breaks(curve_b, n_segments)
    if initial_a.size != n_segments + 1 or initial_b.size != n_segments + 1:
        raise ValueError("initial break arrays must have n_segments + 1 entries")
    final_a = initial_a.copy()
    final_b = initial_b.copy()
    fixed_interior_indices = fixed_interior_indices or set()
    rotations = []
    intersections = []
    for i in range(1, n_segments):
        if i in fixed_interior_indices:
            intersections.append({"cut": i, "fixed": True, "reason": "first_layer_arclength_constraint"})
            continue
        rotation = optimize_cut_direction_by_midpoint_rotation(curve_a, curve_b, float(initial_a[i]), float(initial_b[i]))
        a_low = 0.5 * (initial_a[i - 1] + initial_a[i])
        a_high = 0.5 * (initial_a[i] + initial_a[i + 1])
        b_low = 0.5 * (initial_b[i - 1] + initial_b[i])
        b_high = 0.5 * (initial_b[i] + initial_b[i + 1])
        hit_a = intersect_curve_with_rotated_line(curve_a, rotation["midpoint"], rotation["direction"], float(initial_a[i]), float(a_low), float(a_high))
        hit_b = intersect_curve_with_rotated_line(curve_b, rotation["midpoint"], rotation["direction"], float(initial_b[i]), float(b_low), float(b_high))
        final_a[i] = hit_a["u"]
        final_b[i] = hit_b["u"]
        rotations.append(rotation)
        intersections.append({"cut": i, "a": hit_a, "b": hit_b})

    metrics = []
    for i in range(n_segments + 1):
        dot_a, dot_b = cut_orthogonality(curve_a, curve_b, float(final_a[i]), float(final_b[i]))
        metrics.append(
            {
                "cut": i,
                "a_parameter": float(final_a[i]),
                "b_parameter": float(final_b[i]),
                "abs_dot_a": dot_a,
                "abs_dot_b": dot_b,
                "start": np.asarray(curve_a(float(final_a[i])), dtype=float),
                "end": np.asarray(curve_b(float(final_b[i])), dtype=float),
            }
        )
    metadata = {
        "method": "midpoint_rotation_reintersection",
        "a_arclength": length_a,
        "b_arclength": length_b,
        "initialization": initial_metadata or {"method": "equal_arclength"},
        "initial_a": initial_a,
        "initial_b": initial_b,
        "final_a": final_a,
        "final_b": final_b,
        "fixed_interior_indices": sorted(int(i) for i in fixed_interior_indices),
        "rotations": rotations,
        "intersections": intersections,
        "max_line_intersection_residual": max(
            [entry["a"]["residual"] for entry in intersections if "a" in entry]
            + [entry["b"]["residual"] for entry in intersections if "b" in entry]
            + [0.0]
        ),
        "cuts": metrics,
    }
    return final_a, final_b, metadata

def average_direction(direction_a: np.ndarray, direction_b: np.ndarray) -> np.ndarray:
    a = unit_vector(np.asarray(direction_a, dtype=float))
    b = unit_vector(np.asarray(direction_b, dtype=float))
    if float(np.dot(a, b)) < 0.0:
        b = -b
    averaged = a + b
    if float(np.linalg.norm(averaged)) <= 1.0e-12:
        averaged = a
    return unit_vector(averaged)

def center_curve_direction(curve) -> np.ndarray:
    return unit_vector(np.asarray(curve(1.0), dtype=float) - np.asarray(curve(0.0), dtype=float))

def distance_to_curve(point: np.ndarray, curve, samples: int = 160) -> float:
    pts = np.asarray(curve(np.linspace(0.0, 1.0, samples)), dtype=float)
    return float(np.min(np.linalg.norm(pts - np.asarray(point, dtype=float), axis=1)))

def set_cut_by_line_direction(
    curve_a,
    curve_b,
    a_values: np.ndarray,
    b_values: np.ndarray,
    index: int,
    direction: np.ndarray,
) -> tuple[float, float, dict[str, Any]]:
    old_a = float(a_values[index])
    old_b = float(b_values[index])
    start = np.asarray(curve_a(old_a), dtype=float)
    end = np.asarray(curve_b(old_b), dtype=float)
    midpoint = 0.5 * (start + end)
    direction = unit_vector(np.asarray(direction, dtype=float))
    hit_a = intersect_curve_with_line_near_point(curve_a, midpoint, direction, start)
    hit_b = intersect_curve_with_line_near_point(curve_b, midpoint, direction, end)
    return (
        float(hit_a["u"]),
        float(hit_b["u"]),
        {
            "cut": int(index),
            "direction": direction,
            "old_a": old_a,
            "old_b": old_b,
            "new_a": float(hit_a["u"]),
            "new_b": float(hit_b["u"]),
            "a": hit_a,
            "b": hit_b,
        },
    )

def set_cut_by_translated_center_outer_midpoint_line(
    curve_a,
    curve_b,
    a_values: np.ndarray,
    b_values: np.ndarray,
    index: int,
    direction: np.ndarray,
    center_curve,
    outer_index: int,
) -> tuple[float, float, dict[str, Any]]:
    old_a = float(a_values[index])
    old_b = float(b_values[index])
    start = np.asarray(curve_value(curve_a, old_a), dtype=float)
    end = np.asarray(curve_value(curve_b, old_b), dtype=float)
    direction = unit_vector(np.asarray(direction, dtype=float))
    distance_a = distance_to_curve(start, center_curve)
    distance_b = distance_to_curve(end, center_curve)
    pivot = "a" if distance_a <= distance_b else "b"

    center_midpoint = np.asarray(center_curve(0.5), dtype=float)
    outer_a = np.asarray(curve_value(curve_a, float(a_values[outer_index])), dtype=float)
    outer_b = np.asarray(curve_value(curve_b, float(b_values[outer_index])), dtype=float)
    outer_midpoint = 0.5 * (outer_a + outer_b)
    translated_midpoint = 0.5 * (center_midpoint + outer_midpoint)

    hit_a = intersect_curve_with_line_near_point(curve_a, translated_midpoint, direction, start)
    hit_b = intersect_curve_with_line_near_point(curve_b, translated_midpoint, direction, end)
    new_a = unwrap_parameter_near(float(hit_a["u"]), old_a)
    new_b = unwrap_parameter_near(float(hit_b["u"]), old_b)
    return (
        new_a,
        new_b,
        {
            "cut": int(index),
            "pivot": pivot,
            "pivot_rule": "nearest_center_endpoint_for_rotation_direction_only",
            "position_rule": "translated_through_midpoint_between_center_edge_midpoint_and_outer_cut_midpoint",
            "requested_direction": direction,
            "direction": direction,
            "direction_blend_fraction": 1.0,
            "old_a": old_a,
            "old_b": old_b,
            "new_a": new_a,
            "new_b": new_b,
            "raw_new_a": float(hit_a["u"]),
            "raw_new_b": float(hit_b["u"]),
            "distance_a_to_center": distance_a,
            "distance_b_to_center": distance_b,
            "center_midpoint": center_midpoint,
            "outer_midpoint": outer_midpoint,
            "translated_midpoint": translated_midpoint,
            "a": hit_a,
            "b": hit_b,
        },
    )

def tune_center_adjacent_extrapolated_cut(
    curve_a,
    curve_b,
    a_values: np.ndarray,
    b_values: np.ndarray,
    *,
    first_index: int,
    outer_index: int,
    center_curve,
    label: str,
    preserve_first_midpoint: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    a_values = np.asarray(a_values, dtype=float).copy()
    b_values = np.asarray(b_values, dtype=float).copy()
    n = a_values.size - 1
    if not (0 < first_index < n and 0 < outer_index < n):
        return a_values, b_values, {"label": label, "enabled": False, "reason": "cut index outside interior range"}

    rotation = optimize_cut_direction_by_midpoint_rotation(curve_a, curve_b, float(a_values[outer_index]), float(b_values[outer_index]))
    new_outer_a, new_outer_b, outer_record = set_cut_by_line_direction(curve_a, curve_b, a_values, b_values, outer_index, rotation["direction"])
    a_values[outer_index] = new_outer_a
    b_values[outer_index] = new_outer_b

    center_dir = center_curve_direction(center_curve)
    blended = average_direction(rotation["direction"], center_dir)
    if preserve_first_midpoint:
        new_first_a, new_first_b, first_record = set_cut_by_line_direction(
            curve_a,
            curve_b,
            a_values,
            b_values,
            first_index,
            blended,
        )
    else:
        new_first_a, new_first_b, first_record = set_cut_by_translated_center_outer_midpoint_line(
            curve_a,
            curve_b,
            a_values,
            b_values,
            first_index,
            blended,
            center_curve,
            outer_index,
        )
    a_values[first_index] = new_first_a
    b_values[first_index] = new_first_b

    return (
        a_values,
        b_values,
        {
            "label": label,
            "enabled": True,
            "method": "outer_neighbor_orthogonal_rotation_then_center_average",
            "first_index": int(first_index),
            "outer_index": int(outer_index),
            "center_direction": center_dir,
            "outer_optimized_direction": rotation["direction"],
            "blended_first_direction": blended,
            "outer_rotation": rotation,
            "outer_update": outer_record,
            "first_update": first_record,
        },
    )
