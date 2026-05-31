"""Matrix-free geometric multigrid linear solvers."""

from .jax import (
    build_field_operator_hierarchy,
    build_operator_hierarchy_from_components,
    field_operator_residual,
    restrict_field_co_hierarchy,
    restrict_field_inner_hierarchy,
    solve_field_operator_gmg,
    solve_field_operator_gmg_batched,
    solve_field_operator_gmg_vcycle_batched,
)
from .structured_jax import (
    compressed_fields_to_structured_tiles,
    compressed_distribution_to_structured_tiles,
    is_structured_field_tiles,
    is_structured_distribution_tiles,
    solve_field_operator_gmg_structured_batched,
    solve_field_operator_gmg_structured_tile_batched,
    structured_field_operator_residual_batched,
    structured_field_matvec_batched,
    structured_distribution_to_compressed,
    structured_tiles_to_compressed_fields,
)

__all__ = [
    "build_field_operator_hierarchy",
    "build_operator_hierarchy_from_components",
    "field_operator_residual",
    "restrict_field_co_hierarchy",
    "restrict_field_inner_hierarchy",
    "solve_field_operator_gmg",
    "solve_field_operator_gmg_batched",
    "solve_field_operator_gmg_structured_batched",
    "solve_field_operator_gmg_structured_tile_batched",
    "solve_field_operator_gmg_vcycle_batched",
    "compressed_fields_to_structured_tiles",
    "compressed_distribution_to_structured_tiles",
    "is_structured_field_tiles",
    "is_structured_distribution_tiles",
    "structured_field_operator_residual_batched",
    "structured_field_matvec_batched",
    "structured_distribution_to_compressed",
    "structured_tiles_to_compressed_fields",
]
