"""Field-equation adapters for solver requests."""

from genejax_refactor.field_solver.equations.assembly import (
    assemble_ampere_request,
    assemble_field_operator_hierarchy_from_components,
    assemble_field_rhs,
    assemble_ohm_request,
    assemble_quasineutrality_request,
)
from genejax_refactor.field_solver.equations.coefficients import (
    build_field_equation_caches,
    field_xi_lambda,
    host_field_xi_lambda,
    host_ohm_xi,
    ohm_xi,
    restrict_field_co_levels,
    restrict_field_inner_levels,
)
from genejax_refactor.field_solver.equations.types import (
    FieldEquationKind,
    FieldEquationRequest,
    FieldEquationStaticCaches,
)

__all__ = [
    "FieldEquationKind",
    "FieldEquationRequest",
    "FieldEquationStaticCaches",
    "assemble_ampere_request",
    "assemble_field_operator_hierarchy_from_components",
    "assemble_field_rhs",
    "assemble_ohm_request",
    "assemble_quasineutrality_request",
    "build_field_equation_caches",
    "field_xi_lambda",
    "host_field_xi_lambda",
    "host_ohm_xi",
    "ohm_xi",
    "restrict_field_co_levels",
    "restrict_field_inner_levels",
]
