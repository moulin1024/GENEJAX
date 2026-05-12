"""Ring-region partitioning helpers."""

from .area import ring_aspect_metrics, smooth_strip_area_breaks, strip_area_metrics
from .curve import (
    arclength_breaks,
    arclength_distances_at_parameters,
    arclength_parameters_at_distances,
    arclength_parameters_at_fractions,
    curve_arclength,
    curve_derivative_value,
    curve_sample,
    curve_value,
    cut_orthogonality,
    intersect_curve_with_line_near_point,
    line_cross_residual,
    patch_polygon,
    recompute_cut_metrics,
    rotate_vector,
    tangent_abs_dot,
    unit_vector,
    unwrap_parameter_near,
    wrap_parameter,
)
from ..cuts import (
    DEFAULT_CENTER_EDGE_FIRST_LAYER_FRACTION,
    average_direction,
    center_curve_direction,
    distance_to_curve,
    first_layer_redistributed_distances,
    impose_endpoint_first_layer_arclength,
    inner_normal_breaks_from_first_layer,
    midpoint_rotated_breaks,
    midpoint_rotated_breaks_from_first_layer,
    optimize_cut_direction_by_midpoint_rotation,
    project_outer_breaks_to_inner_normals,
    set_cut_by_line_direction,
    set_cut_by_translated_center_outer_midpoint_line,
    tune_center_adjacent_extrapolated_cut,
)
from .subdivision import curvature_weighted_arclength_breaks, select_ring_orientation, subdivide_l5_l7

__all__ = [name for name in globals() if not name.startswith("_")]
