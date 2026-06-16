"""Assemble field-equation solver requests from equation coefficients."""

from __future__ import annotations

import jax.numpy as jnp

from genejax_refactor.field_solver.equations.coefficients import (
    restrict_field_co_levels,
    restrict_field_inner_levels,
)
from genejax_refactor.field_solver.equations.types import (
    FieldEquationRequest,
    FieldEquationStaticCaches,
)
from genejax_refactor.field_solver.operators import (
    build_operator_hierarchy_from_base_lambda_terms,
    build_operator_hierarchy_from_components,
)


def assemble_field_rhs(source, static):
    """Assemble a full compressed RHS with fixed boundary rows."""

    arrays = static.field_solver_arrays
    rhs = jnp.zeros((arrays["n_points"],), dtype=jnp.float64)
    rhs = rhs.at[arrays["inner0"]].set(source[arrays["inner0"]])
    return rhs.at[arrays["boundary0"]].set(arrays["boundary_rhs"])


def assemble_field_operator_hierarchy_from_components(
    co_levels,
    xi_levels,
    lambda_levels,
    source,
    static,
) -> tuple[object, object, object, tuple[dict[str, object], ...]]:
    """Assemble finest operator/RHS plus rediscretized GMG hierarchy."""

    levels = build_operator_hierarchy_from_components(co_levels, xi_levels, lambda_levels, static)
    coeffs = levels[0]["coeffs"]
    diag = levels[0]["diag"]
    rhs = assemble_field_rhs(source, static)
    return coeffs, rhs, diag, levels


def assemble_quasineutrality_request(
    co,
    source,
    static,
    caches: FieldEquationStaticCaches,
) -> FieldEquationRequest:
    """Build a quasineutrality solver request for one plane."""

    coeffs, rhs, diag, levels = assemble_field_operator_hierarchy_from_components(
        restrict_field_co_levels(co, static),
        caches.quasineutrality["xi_levels"],
        caches.quasineutrality["lambda_levels"],
        source,
        static,
    )
    return FieldEquationRequest("quasineutrality", coeffs, rhs, diag, levels)


def assemble_ampere_request(
    source,
    static,
    caches: FieldEquationStaticCaches,
) -> FieldEquationRequest:
    """Build an Ampere-law request from its static operator cache."""

    rhs = assemble_field_rhs(source, static)
    return FieldEquationRequest(
        "ampere",
        caches.ampere["coeffs"],
        rhs,
        caches.ampere["diag"],
        caches.ampere["levels"],
    )


def assemble_ohm_request(
    lambda_values,
    source,
    static,
    caches: FieldEquationStaticCaches,
) -> FieldEquationRequest:
    """Build an Ohm-law request for one plane."""

    lambda_inner = lambda_values[static.field_solver_arrays["inner0"]]
    lambda_levels = restrict_field_inner_levels(lambda_inner, static)
    if "base_levels" in caches.ohm:
        levels = build_operator_hierarchy_from_base_lambda_terms(
            caches.ohm["base_levels"],
            lambda_levels,
            static,
        )
        coeffs = {
            "coeffs_base": levels[0]["coeffs_base"],
            "lambda": levels[0]["lambda"],
        }
        diag = levels[0]["diag"]
        rhs = assemble_field_rhs(source, static)
    else:
        coeffs, rhs, diag, levels = assemble_field_operator_hierarchy_from_components(
            caches.ohm["co_levels"],
            caches.ohm["xi_levels"],
            lambda_levels,
            source,
            static,
        )
    return FieldEquationRequest("ohm", coeffs, rhs, diag, levels)
