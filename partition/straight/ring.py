"""Compatibility exports for the relocated ring/divertor partition modules."""

from __future__ import annotations

from ..divertor import width_guided_breaks_from_endpoint
from ..ring import (
    DEFAULT_CENTER_EDGE_FIRST_LAYER_FRACTION,
    arclength_breaks,
    arclength_distances_at_parameters,
    arclength_parameters_at_distances,
    arclength_parameters_at_fractions,
    average_direction,
    center_curve_direction,
    curve_arclength,
    curve_derivative_value,
    curve_sample,
    curve_value,
    cut_orthogonality,
    curvature_weighted_arclength_breaks,
    distance_to_curve,
    first_layer_redistributed_distances,
    impose_endpoint_first_layer_arclength,
    inner_normal_breaks_from_first_layer,
    intersect_curve_with_line_near_point,
    line_cross_residual,
    midpoint_rotated_breaks,
    midpoint_rotated_breaks_from_first_layer,
    optimize_cut_direction_by_midpoint_rotation,
    patch_polygon,
    project_outer_breaks_to_inner_normals,
    recompute_cut_metrics,
    ring_aspect_metrics,
    rotate_vector,
    select_ring_orientation,
    set_cut_by_line_direction,
    set_cut_by_translated_center_outer_midpoint_line,
    smooth_strip_area_breaks,
    strip_area_metrics,
    subdivide_l5_l7,
    tangent_abs_dot,
    tune_center_adjacent_extrapolated_cut,
    unit_vector,
    unwrap_parameter_near,
    wrap_parameter,
)

__all__ = [name for name in globals() if not name.startswith("_")]
