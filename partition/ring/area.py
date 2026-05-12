"""Area and aspect smoothing diagnostics for strip-like partitions."""

from __future__ import annotations

from typing import Any

import numpy as np

from .curve import arclength_distances_at_parameters, arclength_parameters_at_distances

def ring_aspect_metrics(l5, l7, s_values, t_values) -> dict[str, Any]:
    """Estimate ring interval aspect ratios in arclength coordinates."""
    s_values = np.asarray(s_values, dtype=float)
    t_values = np.asarray(t_values, dtype=float)
    s_dist, _ = arclength_distances_at_parameters(l5, s_values)
    t_dist, _ = arclength_distances_at_parameters(l7, t_values)
    cut_lengths = np.linalg.norm(l7(t_values) - l5(s_values), axis=1)
    longitudinal = 0.5 * (np.diff(s_dist) + np.diff(t_dist))
    transverse = 0.5 * (cut_lengths[:-1] + cut_lengths[1:])
    eps = 1.0e-300
    aspect = np.maximum(longitudinal / np.maximum(transverse, eps), transverse / np.maximum(longitudinal, eps))
    approx_area = longitudinal * transverse
    return {
        "longitudinal": longitudinal,
        "transverse": transverse,
        "cut_lengths": cut_lengths,
        "aspect": aspect,
        "approx_area": approx_area,
        "max_aspect": float(np.max(aspect)),
        "min_aspect": float(np.min(aspect)),
        "mean_aspect": float(np.mean(aspect)),
        "p95_aspect": float(np.quantile(aspect, 0.95)),
        "area_ratio": float(np.max(approx_area) / max(float(np.min(approx_area)), eps)),
    }

def strip_area_metrics(curve_a, curve_b, a_values: np.ndarray, b_values: np.ndarray) -> dict[str, Any]:
    """Compute cheap strip-cell area estimates and adjacent log-area jumps."""

    a_values = np.asarray(a_values, dtype=float)
    b_values = np.asarray(b_values, dtype=float)
    a_dist, _ = arclength_distances_at_parameters(curve_a, a_values)
    b_dist, _ = arclength_distances_at_parameters(curve_b, b_values)
    widths = np.linalg.norm(np.asarray(curve_a(a_values), dtype=float) - np.asarray(curve_b(b_values), dtype=float), axis=1)
    longitudinal = 0.5 * (np.diff(a_dist) + np.diff(b_dist))
    transverse = 0.5 * (widths[:-1] + widths[1:])
    areas = np.maximum(longitudinal * transverse, 1.0e-300)
    eps = 1.0e-300
    log_areas = np.log(np.maximum(areas, eps))
    log_jumps = np.diff(log_areas)
    return {
        "areas": areas,
        "log_area_jumps": log_jumps,
        "max_abs_log_area_jump": float(np.max(np.abs(log_jumps))) if log_jumps.size else 0.0,
        "rms_log_area_jump": float(np.sqrt(np.mean(log_jumps * log_jumps))) if log_jumps.size else 0.0,
        "area_min": float(np.min(areas)) if areas.size else 0.0,
        "area_max": float(np.max(areas)) if areas.size else 0.0,
        "area_ratio": float(np.max(areas) / max(float(np.min(areas)), eps)) if areas.size else 1.0,
    }

def smooth_strip_area_breaks(
    curve_a,
    curve_b,
    a_values: np.ndarray,
    b_values: np.ndarray,
    *,
    fixed_indices: set[int] | list[int] | tuple[int, ...] | None = None,
    label: str = "strip",
    max_local_arclength_fraction: float = 0.28,
    orthogonality_weight: float = 0.08,
    movement_weight: float = 0.02,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Lightly smooth adjacent face areas by fast cumulative redistribution."""

    initial_a = np.asarray(a_values, dtype=float)
    initial_b = np.asarray(b_values, dtype=float)
    if initial_a.shape != initial_b.shape:
        raise ValueError("strip break arrays must have matching shape")
    n_segments = int(initial_a.size - 1)
    fixed = {0, n_segments}
    fixed.update(int(i) for i in (fixed_indices or []) if 0 <= int(i) <= n_segments)
    movable = [i for i in range(1, n_segments) if i not in fixed]
    before = strip_area_metrics(curve_a, curve_b, initial_a, initial_b)
    if not movable:
        return initial_a, initial_b, {
            "enabled": False,
            "label": label,
            "reason": "no movable interior cuts",
            "fixed_indices": sorted(fixed),
            "before": before,
            "after": before,
        }

    initial_a_dist, a_total = arclength_distances_at_parameters(curve_a, initial_a)
    initial_b_dist, b_total = arclength_distances_at_parameters(curve_b, initial_b)

    before_area_objective = float(np.sum(before["log_area_jumps"] * before["log_area_jumps"]))
    final_a_dist = initial_a_dist.copy()
    final_b_dist = initial_b_dist.copy()
    fixed_sorted = sorted(fixed)
    areas = np.asarray(before["areas"], dtype=float)
    log_areas = np.log(np.maximum(areas, 1.0e-300))
    smooth_log = log_areas.copy()
    for _ in range(3):
        if smooth_log.size > 2:
            smooth_log[1:-1] = 0.25 * smooth_log[:-2] + 0.50 * smooth_log[1:-1] + 0.25 * smooth_log[2:]

    blend = float(np.clip(max_local_arclength_fraction, 0.0, 1.0))
    redistribution_records = []
    for lo, hi in zip(fixed_sorted[:-1], fixed_sorted[1:]):
        if hi - lo <= 1:
            continue
        cell_slice = slice(lo, hi)
        pa = np.asarray(curve_a(initial_a[lo : hi + 1]), dtype=float)
        pb = np.asarray(curve_b(initial_b[lo : hi + 1]), dtype=float)
        widths = np.maximum(np.linalg.norm(pa - pb, axis=1), 1.0e-12)
        width_cell = 0.5 * (widths[:-1] + widths[1:])
        target_area = np.exp(smooth_log[cell_slice])
        weights = np.maximum(target_area / np.maximum(width_cell, 1.0e-12), 1.0e-12)
        cumulative = np.r_[0.0, np.cumsum(weights)]
        cumulative /= cumulative[-1]
        target_a = initial_a_dist[lo] + cumulative * (initial_a_dist[hi] - initial_a_dist[lo])
        target_b = initial_b_dist[lo] + cumulative * (initial_b_dist[hi] - initial_b_dist[lo])
        final_a_dist[lo + 1 : hi] = (1.0 - blend) * initial_a_dist[lo + 1 : hi] + blend * target_a[1:-1]
        final_b_dist[lo + 1 : hi] = (1.0 - blend) * initial_b_dist[lo + 1 : hi] + blend * target_b[1:-1]
        redistribution_records.append({"start_index": lo, "end_index": hi, "n_cells": hi - lo})

    final_a, _ = arclength_parameters_at_distances(curve_a, final_a_dist)
    final_b, _ = arclength_parameters_at_distances(curve_b, final_b_dist)
    after = strip_area_metrics(curve_a, curve_b, final_a, final_b)
    return final_a, final_b, {
        "enabled": True,
        "label": label,
        "method": "fast_width_weighted_log_area_redistribution",
        "success": True,
        "message": "single-pass cumulative redistribution completed",
        "fixed_indices": sorted(fixed),
        "movable_indices": movable,
        "max_local_arclength_fraction": float(max_local_arclength_fraction),
        "blend": blend,
        "redistribution_segments": redistribution_records,
        "initial_objective_log_area": before_area_objective,
        "final_objective_log_area": float(np.sum(np.asarray(after["log_area_jumps"]) ** 2)),
        "before": before,
        "after": after,
    }
