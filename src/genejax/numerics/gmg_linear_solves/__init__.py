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

__all__ = [
    "build_field_operator_hierarchy",
    "build_operator_hierarchy_from_components",
    "field_operator_residual",
    "restrict_field_co_hierarchy",
    "restrict_field_inner_hierarchy",
    "solve_field_operator_gmg",
    "solve_field_operator_gmg_batched",
    "solve_field_operator_gmg_vcycle_batched",
]
