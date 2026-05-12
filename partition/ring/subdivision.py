"""Ring-region orientation and subdivision."""

from __future__ import annotations

import pickle
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from ..straight.cad import reverse_bspline
from ..straight.common import OutputPaths, as_jsonable, line_bspline, signed_area, write_json
from ..straight.features import curvature
from .area import ring_aspect_metrics
from .curve import (
    arclength_breaks,
    arclength_parameters_at_fractions,
    curve_arclength,
    curve_value,
    cut_orthogonality,
    patch_polygon,
    recompute_cut_metrics,
)
from ..cuts import (
    DEFAULT_CENTER_EDGE_FIRST_LAYER_FRACTION,
    inner_normal_breaks_from_first_layer,
    tune_center_adjacent_extrapolated_cut,
)

def curvature_weighted_arclength_breaks(
    curve,
    n_segments: int,
    *,
    weight: float,
    power: float = 1.0,
    n_grid: int = 20001,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Break a curve uniformly in a curvature-weighted arclength coordinate.

    The returned second array is the ordinary arclength fraction at each break.
    It is useful for pairing a high-curvature outer boundary with an inner
    boundary without losing their coarse angular correspondence.
    """
    if weight <= 0.0:
        breaks, length = arclength_breaks(curve, n_segments, n_grid=n_grid)
        return breaks, np.linspace(0.0, 1.0, n_segments + 1), {
            "enabled": False,
            "arclength": length,
            "weighted_arclength": length,
            "weight": float(weight),
            "power": float(power),
        }
    u = np.linspace(0.0, 1.0, n_grid)
    points = curve(u)
    segment_lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    length = np.r_[0.0, np.cumsum(segment_lengths)]
    kappa = np.abs(curvature(curve, u))
    scale = float(np.quantile(kappa, 0.95))
    if not np.isfinite(scale) or scale <= 1.0e-14:
        scale = float(np.max(kappa))
    if not np.isfinite(scale) or scale <= 1.0e-14:
        scale = 1.0
    density_nodes = 1.0 + float(weight) * np.clip(kappa / scale, 0.0, 20.0) ** float(power)
    density_segments = 0.5 * (density_nodes[:-1] + density_nodes[1:])
    weighted = np.r_[0.0, np.cumsum(segment_lengths * density_segments)]
    targets = np.linspace(0.0, weighted[-1], n_segments + 1)
    breaks = np.interp(targets, weighted, u)
    arclength_at_breaks = np.interp(breaks, u, length)
    fractions = arclength_at_breaks / max(float(length[-1]), 1.0e-300)
    return breaks, fractions, {
        "enabled": True,
        "weight": float(weight),
        "power": float(power),
        "curvature_scale_quantile": 0.95,
        "curvature_scale": scale,
        "max_abs_curvature": float(np.max(kappa)),
        "arclength": float(length[-1]),
        "weighted_arclength": float(weighted[-1]),
        "break_arclength_fractions": fractions,
    }

def select_ring_orientation(l5, l7, n_segments: int) -> tuple[Any, Any, dict[str, Any]]:
    """Choose the L5/L7 direction pairing with local, well-balanced initial cuts."""
    candidates = [
        ("L5_forward_L7_forward", l5, l7),
        ("L5_forward_L7_reverse", l5, reverse_bspline(l7)),
        ("L5_reverse_L7_forward", reverse_bspline(l5), l7),
        ("L5_reverse_L7_reverse", reverse_bspline(l5), reverse_bspline(l7)),
    ]
    diagnostics = []
    best = None
    for name, candidate_l5, candidate_l7 in candidates:
        s_breaks, l5_length = arclength_breaks(candidate_l5, n_segments)
        t_breaks, l7_length = arclength_breaks(candidate_l7, n_segments)
        cut_lengths = [
            float(np.linalg.norm(candidate_l7(float(t_breaks[i])) - candidate_l5(float(s_breaks[i]))))
            for i in range(n_segments + 1)
        ]
        areas = [
            abs(signed_area(patch_polygon(candidate_l5, candidate_l7, float(s_breaks[i]), float(s_breaks[i + 1]), float(t_breaks[i]), float(t_breaks[i + 1]))))
            for i in range(n_segments)
        ]
        areas_array = np.asarray(areas)
        area_ratio = float(np.max(areas_array) / max(np.min(areas_array), 1.0e-14))
        area_signs = [
            np.sign(signed_area(patch_polygon(candidate_l5, candidate_l7, float(s_breaks[i]), float(s_breaks[i + 1]), float(t_breaks[i]), float(t_breaks[i + 1]))))
            for i in range(n_segments)
        ]
        sign_changes = int(np.sum(np.asarray(area_signs) != area_signs[0])) if area_signs else 0
        score = float(np.mean(cut_lengths) + 0.25 * np.max(cut_lengths) + 0.015 * area_ratio + 10.0 * sign_changes)
        record = {
            "name": name,
            "score": score,
            "mean_cut_length": float(np.mean(cut_lengths)),
            "max_cut_length": float(np.max(cut_lengths)),
            "area_min": float(np.min(areas_array)),
            "area_max": float(np.max(areas_array)),
            "area_ratio": area_ratio,
            "area_sign_changes": sign_changes,
            "l5_arclength": l5_length,
            "l7_arclength": l7_length,
        }
        diagnostics.append(record)
        # When forward/forward and reverse/reverse are geometrically equivalent,
        # prefer reverse/reverse.  This matches the ring convention used by the
        # step-by-step workflow: start cut q6-q7 and end cut q5-q7.
        tie_break = 0 if name == "L5_reverse_L7_reverse" else 1
        score_tolerance = 1.0e-9
        if best is None or score < best[0] - score_tolerance or (abs(score - best[0]) <= score_tolerance and tie_break < best[1]):
            best = (score, tie_break, name, candidate_l5, candidate_l7)
    assert best is not None
    return best[3], best[4], {"selected": best[2], "candidates": diagnostics}

def subdivide_l5_l7(
    cad: dict[str, Any],
    out: OutputPaths,
    make_plots: bool,
    n_quads: int = 9,
    *,
    fixed_center_edges: bool = False,
    curvature_weight: float = 0.0,
    curvature_power: float = 1.0,
    center_edge_first_layer_fraction: float = DEFAULT_CENTER_EDGE_FIRST_LAYER_FRACTION,
) -> dict[str, Any]:
    curves = cad["curves"]
    l5, l7, orientation = select_ring_orientation(curves["L5"], curves["L7"], n_quads)
    if fixed_center_edges and "L5_reverse" not in orientation.get("selected", ""):
        raise RuntimeError(
            "optimized center-quad ring endpoints require the step-by-step ring convention "
            "with reversed L5, so the first ring cut is q6-q7 and the last is q5-q7"
        )
    total_area = abs(signed_area(patch_polygon(l5, l7, 0.0, 1.0, 0.0, 1.0)))
    initial_metadata = {"method": "equal_arclength"}
    initial_s = initial_t = None
    if curvature_weight > 0.0:
        initial_s, l5_fractions, weighted_metadata = curvature_weighted_arclength_breaks(
            l5,
            n_quads,
            weight=curvature_weight,
            power=curvature_power,
        )
        initial_t, _ = arclength_parameters_at_fractions(l7, l5_fractions)
        initial_metadata = {
            "method": "outer_curvature_weighted_arclength",
            "outer_curve": "L5",
            "paired_inner_curve": "L7",
            "inner_pairing": "same_outer_ordinary_arclength_fraction",
            "curvature_weighted_outer": weighted_metadata,
        }
    if initial_s is None:
        initial_s, _ = arclength_breaks(l5, n_quads)
    if initial_t is None:
        initial_t, _ = arclength_breaks(l7, n_quads)
    s_breaks, t_breaks, cut_optimization = inner_normal_breaks_from_first_layer(
        l5,
        l7,
        n_quads,
        initial_a=initial_s,
        initial_b=initial_t,
        initial_metadata=initial_metadata,
        start_edge_length=curve_arclength(curves["L11"]),
        end_edge_length=curve_arclength(curves["L10"]),
        center_edge_first_layer_fraction=center_edge_first_layer_fraction,
    )
    first_layer_metadata = cut_optimization["initialization"]["first_layer_center_quad_half_edge_constraint"]
    center_adjacent_angle_tuning = []
    if n_quads >= 4:
        s_breaks, t_breaks, record = tune_center_adjacent_extrapolated_cut(
            l5,
            l7,
            s_breaks,
            t_breaks,
            first_index=1,
            outer_index=2,
            center_curve=reverse_bspline(curves["L11"]),
            label="ring_start_from_L11",
        )
        center_adjacent_angle_tuning.append(record)
        s_breaks, t_breaks, record = tune_center_adjacent_extrapolated_cut(
            l5,
            l7,
            s_breaks,
            t_breaks,
            first_index=n_quads - 1,
            outer_index=n_quads - 2,
            center_curve=curves["L10"],
            label="ring_end_from_L10",
        )
        center_adjacent_angle_tuning.append(record)
        cut_optimization["center_adjacent_angle_tuning"] = center_adjacent_angle_tuning
        cut_optimization["final_a"] = s_breaks
        cut_optimization["final_b"] = t_breaks
        cut_optimization["cuts"] = recompute_cut_metrics(l5, l7, s_breaks, t_breaks)
        residuals = []
        for record in center_adjacent_angle_tuning:
            if record.get("enabled"):
                residuals.extend(
                    [
                        record["outer_update"]["a"]["residual"],
                        record["outer_update"]["b"]["residual"],
                        record["first_update"]["a"]["residual"],
                        record["first_update"]["b"]["residual"],
                    ]
                )
        cut_optimization["max_line_intersection_residual"] = max([float(cut_optimization.get("max_line_intersection_residual", 0.0)), *residuals])
    ring_metrics = ring_aspect_metrics(l5, l7, s_breaks, t_breaks)
    ring_aspect_optimization = {
        "enabled": False,
        "reason": "disabled while replacing the old ring optimizer with inner-boundary width redistribution",
        "before": ring_metrics,
        "after": ring_metrics,
    }
    l5_length = cut_optimization["a_arclength"]
    l7_length = cut_optimization["b_arclength"]
    fixed_endpoint_cuts = {}
    if fixed_center_edges:
        fixed_endpoint_cuts = {
            0: (reverse_bspline(curves["L11"]), "optimized_center_quad:L11_reversed"),
            n_quads: (curves["L10"], "optimized_center_quad:L10"),
        }

    cuts, quads, samples = {}, {}, {}
    metadata = {
        "n_quads": n_quads,
        "total_area": total_area,
        "target_area": total_area / n_quads,
        "l5_arclength": l5_length,
        "l7_arclength": l7_length,
        "orientation": orientation,
        "ring_curvature_weight": float(curvature_weight),
        "ring_curvature_power": float(curvature_power),
        "center_edge_first_layer_fraction": float(center_edge_first_layer_fraction),
        "cut_optimization": cut_optimization,
        "ring_aspect_optimization": ring_aspect_optimization,
        "first_layer_center_quad_half_edge_constraint": first_layer_metadata,
        "fixed_center_edges": fixed_center_edges,
        "cuts": {},
        "quads": {},
    }
    for i, (s, t) in enumerate(zip(s_breaks, t_breaks)):
        name = f"C{i}"
        if i in fixed_endpoint_cuts:
            cuts[name] = fixed_endpoint_cuts[i][0]
            source_curve = fixed_endpoint_cuts[i][1]
        else:
            cuts[name] = line_bspline(np.asarray(curve_value(l5, float(s)), dtype=float), np.asarray(curve_value(l7, float(t)), dtype=float))
            source_curve = "midpoint_rotated_line"
        samples[name] = cuts[name](np.linspace(0.0, 1.0, 80))
        dot_l5, dot_l7 = cut_orthogonality(l5, l7, float(s), float(t))
        metadata["cuts"][name] = {
            "s_on_L5": float(s),
            "t_on_L7": float(t),
            "start": curve_value(l5, float(s)),
            "end": curve_value(l7, float(t)),
            "source_curve": source_curve,
            "fixed_center_edge": i in fixed_endpoint_cuts,
            "abs_dot_L5_tangent": dot_l5,
            "abs_dot_L7_tangent": dot_l7,
        }
    for i in range(n_quads):
        name = f"Q{i}"
        poly = patch_polygon(l5, l7, float(s_breaks[i]), float(s_breaks[i + 1]), float(t_breaks[i]), float(t_breaks[i + 1]))
        quads[name] = poly
        samples[name] = poly
        metadata["quads"][name] = {
            "s_interval_on_L5": [float(s_breaks[i]), float(s_breaks[i + 1])],
            "t_interval_on_L7": [float(t_breaks[i]), float(t_breaks[i + 1])],
            "signed_area": signed_area(poly),
            "area": abs(signed_area(poly)),
        }

    with out.quads_stem.with_suffix(".pkl").open("wb") as handle:
        pickle.dump({"cuts": cuts, "quads": quads, "ring_curves": {"L5": l5, "L7": l7}, "metadata": metadata}, handle)
    write_json(out.quads_stem.with_suffix(".json"), metadata)
    np.savez(out.quads_stem.with_suffix(".npz"), **samples)

    if make_plots:
        fig, ax = plt.subplots(figsize=(10, 10), dpi=180)
        for name in ("L5", "L7", "L10", "L11"):
            p = curves[name](np.linspace(0.0, 1.0, 600))
            ax.plot(p[:, 0], p[:, 1], lw=2.0 if name in ("L5", "L7") else 1.2, label=name)
        for name, cut in cuts.items():
            p = cut(np.linspace(0.0, 1.0, 80))
            ax.plot(p[:, 0], p[:, 1], "k-", lw=1.1)
            ax.text(p[40, 0], p[40, 1], name, fontsize=7)
        for name, poly in quads.items():
            center = poly.mean(axis=0)
            ax.text(center[0], center[1], f"{name}\n{metadata['quads'][name]['area']:.4f}", ha="center", va="center", fontsize=7)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, lw=0.35)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out.quads_stem.with_suffix(".png"))
        plt.close(fig)

    return {"cuts": cuts, "quads": quads, "ring_curves": {"L5": l5, "L7": l7}, "metadata": metadata}
