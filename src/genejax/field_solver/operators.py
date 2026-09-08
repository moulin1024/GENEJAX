"""Matrix-free field-operator assembly."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp


def build_operator_hierarchy_from_components(
    co_levels: tuple[object, ...],
    xi_levels: tuple[object, ...],
    lambda_levels: tuple[object, ...],
    static,
) -> tuple[dict[str, object], ...]:
    """Assemble rediscretized five-point operators for all GMG levels."""

    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", len(levels)))
    operators = []
    for level_index in range(n_levels):
        coeffs, diag = assemble_level_operator_coeffs(
            co_levels[level_index],
            xi_levels[level_index],
            lambda_levels[level_index],
            levels[level_index],
        )
        operators.append({"coeffs": coeffs, "diag": diag})
    return tuple(operators)


def build_operator_base_hierarchy_from_components(
    co_levels: tuple[object, ...],
    xi_levels: tuple[object, ...],
    static,
) -> tuple[dict[str, object], ...]:
    """Assemble the static part of rediscretized five-point operators."""

    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", len(levels)))
    operators = []
    for level_index in range(n_levels):
        coeffs_base, diag_base = assemble_level_operator_base_coeffs(
            co_levels[level_index],
            xi_levels[level_index],
            levels[level_index],
        )
        operators.append({"coeffs_base": coeffs_base, "diag_base": diag_base})
    return tuple(operators)


def build_operator_hierarchy_from_base_lambda(
    base_levels: tuple[dict[str, object], ...],
    lambda_levels: tuple[object, ...],
    static,
) -> tuple[dict[str, object], ...]:
    """Add dynamic lambda terms to a cached operator base hierarchy."""

    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", len(levels)))
    operators = []
    for level_index in range(n_levels):
        coeffs, diag = add_lambda_to_level_operator_base(
            base_levels[level_index],
            lambda_levels[level_index],
            levels[level_index],
        )
        operators.append({"coeffs": coeffs, "diag": diag})
    return tuple(operators)


def build_operator_hierarchy_from_base_lambda_terms(
    base_levels: tuple[dict[str, object], ...],
    lambda_levels: tuple[object, ...],
    static,
) -> tuple[dict[str, object], ...]:
    """Build operator levels that keep base coefficients and lambda separate."""

    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", len(levels)))
    operators = []
    for level_index in range(n_levels):
        lambda_values = lambda_levels[level_index]
        diag = add_lambda_to_diag_base(
            base_levels[level_index]["diag_base"],
            lambda_values,
            levels[level_index],
        )
        operators.append(
            {
                "coeffs_base": base_levels[level_index]["coeffs_base"],
                "lambda": lambda_values,
                "diag": diag,
            }
        )
    return tuple(operators)


def assemble_level_operator_coeffs(co, xi, lambda_, level: dict[str, Any]):
    """Assemble one level's 5-point stencil coefficients and Jacobi diagonal."""

    coeffs_base, diag_base = assemble_level_operator_base_coeffs(co, xi, level)
    return add_lambda_to_level_operator_base(
        {"coeffs_base": coeffs_base, "diag_base": diag_base},
        lambda_,
        level,
    )


def assemble_level_operator_base_coeffs(co, xi, level: dict[str, Any]):
    """Assemble one level's lambda-independent stencil and diagonal base."""

    fes = level["fes"]
    inner0 = level["inner0"]
    co_center = co[fes[:, 4] - 1]
    c0 = co[fes[:, 0] - 1] + co_center
    c1 = co[fes[:, 1] - 1] + co_center
    c2 = co[fes[:, 2] - 1] + co_center
    c3 = co[fes[:, 3] - 1] + co_center
    c4 = -(c0 + c1 + c2 + c3)
    two_h2_inv = 1.0 / (2.0 * level["spacing"] * level["spacing"])
    xiv = xi * two_h2_inv
    coeffs = jnp.stack(
        [
            -xiv * c0,
            -xiv * c1,
            -xiv * c2,
            -xiv * c3,
            -xiv * c4,
        ],
        axis=1,
    )
    diag = jnp.ones((int(level["n_points"]),), dtype=jnp.float64)
    return coeffs, diag.at[inner0].set(coeffs[:, 4], unique_indices=True)


def add_lambda_to_level_operator_base(base: dict[str, object], lambda_, level: dict[str, Any]):
    """Return an operator level by updating the cached center coefficient."""

    coeffs = base["coeffs_base"].at[:, 4].add(lambda_)
    diag = add_lambda_to_diag_base(base["diag_base"], lambda_, level)
    return coeffs, diag


def add_lambda_to_diag_base(diag_base, lambda_, level: dict[str, Any]):
    """Return a diagonal by updating the cached inner-row diagonal base."""

    return diag_base.at[level["inner0"]].add(lambda_, unique_indices=True)


def materialize_operator_coeffs(coeffs):
    """Return dense stencil coefficients for either array or base+lambda operators."""

    if is_base_lambda_operator(coeffs):
        coeffs_base = coeffs["coeffs_base"]
        lambda_values = coeffs["lambda"]
        if lambda_values.ndim > coeffs_base.ndim - 1:
            coeffs_base = jnp.broadcast_to(coeffs_base, lambda_values.shape + coeffs_base.shape[-1:])
        return coeffs_base.at[..., 4].add(lambda_values)
    return coeffs


def is_base_lambda_operator(coeffs) -> bool:
    return isinstance(coeffs, dict) and "coeffs_base" in coeffs and "lambda" in coeffs


def field_matvec_batched(coeffs, x, static):
    """Compute batched finest-level operator actions."""

    arrays = static.field_solver_arrays
    inner_values = _stencil_inner_values(coeffs, x[:, arrays["fes"] - 1])
    out = jnp.zeros((x.shape[0], arrays["n_points"]), dtype=x.dtype)
    out = out.at[:, arrays["inner0"]].set(inner_values, unique_indices=True)
    out = out.at[:, arrays["boundary0"]].set(x[:, arrays["boundary0"]], unique_indices=True)
    return out.at[:, arrays["ghost0"]].set(x[:, arrays["ghost0"]], unique_indices=True)


def level_field_matvec_batched(coeffs, x, static, level_index: int):
    """Compute batched hierarchy-level operator actions."""

    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index)]
    inner_values = _stencil_inner_values(coeffs, x[:, level["fes"] - 1])
    out = jnp.zeros((x.shape[0], int(level["n_points"])), dtype=x.dtype)
    out = out.at[:, level["inner0"]].set(inner_values, unique_indices=True)
    out = out.at[:, level["boundary0"]].set(x[:, level["boundary0"]], unique_indices=True)
    return out.at[:, level["ghost0"]].set(x[:, level["ghost0"]], unique_indices=True)


def field_operator_residual_batched(coeffs, x, rhs, static):
    """Return ``A @ x - rhs`` for validation and diagnostics."""

    return field_matvec_batched(coeffs, x, static) - rhs


def _stencil_inner_values(coeffs, stencil_values):
    if is_base_lambda_operator(coeffs):
        base_values = jnp.sum(coeffs["coeffs_base"] * stencil_values, axis=2)
        return base_values + coeffs["lambda"] * stencil_values[:, :, 4]
    return jnp.sum(coeffs * stencil_values, axis=2)
