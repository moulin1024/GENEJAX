"""Divertor-specific cut generation for straight base partitions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..cuts import midpoint_rotated_breaks_from_first_layer, tune_center_adjacent_extrapolated_cut
from ..ring.area import smooth_strip_area_breaks
from ..ring.curve import curve_arclength, recompute_cut_metrics
from ..straight.cad import reverse_bspline
from .subdivision import width_guided_breaks_from_endpoint


@dataclass(frozen=True)
class DivertorBreaks:
    left_outer_curve: Any
    left_inner_curve: Any
    right_outer_curve: Any
    right_inner_curve: Any
    divertor_auto: bool
    left_divertor_quads: int
    right_divertor_quads: int
    left_outer_breaks: np.ndarray
    left_inner_breaks: np.ndarray
    right_outer_breaks: np.ndarray
    right_inner_breaks: np.ndarray
    left_divertor_meta: dict[str, Any]
    right_divertor_meta: dict[str, Any]
    left_area_smoothing: dict[str, Any]
    right_area_smoothing: dict[str, Any]


def build_divertor_breaks(
    base: dict[str, Any],
    *,
    divertor_quads: int | None,
    center_edge_first_layer_fraction: float,
) -> DivertorBreaks:
    """Generate left/right divertor cut parameters and diagnostics."""

    left_outer_curve = reverse_bspline(base["L6"])
    left_inner_curve = base["L1"]
    right_outer_curve = base["L2"]
    right_inner_curve = reverse_bspline(base["L4"])

    divertor_auto = divertor_quads is None
    left_initial_metadata = right_initial_metadata = None
    if divertor_auto:
        left_initial_outer, left_initial_inner, left_initial_metadata = width_guided_breaks_from_endpoint(
            left_outer_curve,
            left_inner_curve,
            endpoint_at="start",
            target_step_width_fraction=1.0,
            reserved_opposite_end_arclength=center_edge_first_layer_fraction * curve_arclength(base["L8"]),
            min_segments=3,
        )
        right_initial_outer, right_initial_inner, right_initial_metadata = width_guided_breaks_from_endpoint(
            right_outer_curve,
            right_inner_curve,
            endpoint_at="end",
            target_step_width_fraction=1.0,
            reserved_opposite_end_arclength=center_edge_first_layer_fraction * curve_arclength(base["L9"]),
            min_segments=3,
        )
        left_divertor_quads = int(left_initial_outer.size - 1)
        right_divertor_quads = int(right_initial_outer.size - 1)
    else:
        left_initial_outer = left_initial_inner = None
        right_initial_outer = right_initial_inner = None
        left_divertor_quads = right_divertor_quads = int(divertor_quads)

    left_outer_breaks, left_inner_breaks, left_divertor_meta = midpoint_rotated_breaks_from_first_layer(
        left_outer_curve,
        left_inner_curve,
        left_divertor_quads,
        initial_a=left_initial_outer,
        initial_b=left_initial_inner,
        initial_metadata=left_initial_metadata,
        end_edge_length=curve_arclength(base["L8"]),
        center_edge_first_layer_fraction=center_edge_first_layer_fraction,
    )
    right_outer_breaks, right_inner_breaks, right_divertor_meta = midpoint_rotated_breaks_from_first_layer(
        right_outer_curve,
        right_inner_curve,
        right_divertor_quads,
        initial_a=right_initial_outer,
        initial_b=right_initial_inner,
        initial_metadata=right_initial_metadata,
        start_edge_length=curve_arclength(base["L9"]),
        center_edge_first_layer_fraction=center_edge_first_layer_fraction,
    )

    if left_divertor_quads >= 4:
        left_outer_breaks, left_inner_breaks, left_tuning = tune_center_adjacent_extrapolated_cut(
            left_outer_curve,
            left_inner_curve,
            left_outer_breaks,
            left_inner_breaks,
            first_index=left_divertor_quads - 1,
            outer_index=left_divertor_quads - 2,
            center_curve=base["L8"],
            label="left_divertor_from_L8",
            preserve_first_midpoint=True,
        )
        left_divertor_meta["center_adjacent_angle_tuning"] = left_tuning
        left_divertor_meta["final_a"] = left_outer_breaks
        left_divertor_meta["final_b"] = left_inner_breaks
        left_divertor_meta["cuts"] = recompute_cut_metrics(left_outer_curve, left_inner_curve, left_outer_breaks, left_inner_breaks)
    if right_divertor_quads >= 4:
        right_outer_breaks, right_inner_breaks, right_tuning = tune_center_adjacent_extrapolated_cut(
            right_outer_curve,
            right_inner_curve,
            right_outer_breaks,
            right_inner_breaks,
            first_index=1,
            outer_index=2,
            center_curve=base["L9"],
            label="right_divertor_from_L9",
            preserve_first_midpoint=True,
        )
        right_divertor_meta["center_adjacent_angle_tuning"] = right_tuning
        right_divertor_meta["final_a"] = right_outer_breaks
        right_divertor_meta["final_b"] = right_inner_breaks
        right_divertor_meta["cuts"] = recompute_cut_metrics(right_outer_curve, right_inner_curve, right_outer_breaks, right_inner_breaks)

    left_fixed_indices = {0, left_divertor_quads}
    if left_divertor_quads > 1:
        left_fixed_indices.add(left_divertor_quads - 1)
    left_outer_breaks, left_inner_breaks, left_area_smoothing = smooth_strip_area_breaks(
        left_outer_curve,
        left_inner_curve,
        left_outer_breaks,
        left_inner_breaks,
        fixed_indices=left_fixed_indices,
        label="left_divertor",
    )
    left_divertor_meta["area_smoothing"] = left_area_smoothing
    left_divertor_meta["final_a"] = left_outer_breaks
    left_divertor_meta["final_b"] = left_inner_breaks
    left_divertor_meta["cuts"] = recompute_cut_metrics(left_outer_curve, left_inner_curve, left_outer_breaks, left_inner_breaks)

    right_fixed_indices = {0, right_divertor_quads}
    if right_divertor_quads > 1:
        right_fixed_indices.add(1)
    right_outer_breaks, right_inner_breaks, right_area_smoothing = smooth_strip_area_breaks(
        right_outer_curve,
        right_inner_curve,
        right_outer_breaks,
        right_inner_breaks,
        fixed_indices=right_fixed_indices,
        label="right_divertor",
    )
    right_divertor_meta["area_smoothing"] = right_area_smoothing
    right_divertor_meta["final_a"] = right_outer_breaks
    right_divertor_meta["final_b"] = right_inner_breaks
    right_divertor_meta["cuts"] = recompute_cut_metrics(right_outer_curve, right_inner_curve, right_outer_breaks, right_inner_breaks)

    return DivertorBreaks(
        left_outer_curve=left_outer_curve,
        left_inner_curve=left_inner_curve,
        right_outer_curve=right_outer_curve,
        right_inner_curve=right_inner_curve,
        divertor_auto=divertor_auto,
        left_divertor_quads=left_divertor_quads,
        right_divertor_quads=right_divertor_quads,
        left_outer_breaks=left_outer_breaks,
        left_inner_breaks=left_inner_breaks,
        right_outer_breaks=right_outer_breaks,
        right_inner_breaks=right_inner_breaks,
        left_divertor_meta=left_divertor_meta,
        right_divertor_meta=right_divertor_meta,
        left_area_smoothing=left_area_smoothing,
        right_area_smoothing=right_area_smoothing,
    )
