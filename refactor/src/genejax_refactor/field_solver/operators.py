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


def assemble_level_operator_coeffs(co, xi, lambda_, level: dict[str, Any]):
    """Assemble one level's 5-point stencil coefficients and Jacobi diagonal."""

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
            -xiv * c4 + lambda_,
        ],
        axis=1,
    )
    diag = jnp.ones((int(level["n_points"]),), dtype=jnp.float64)
    return coeffs, diag.at[inner0].set(coeffs[:, 4], unique_indices=True)


def field_matvec_batched(coeffs, x, static):
    """Compute batched finest-level operator actions."""

    arrays = static.field_solver_arrays
    inner_values = jnp.sum(coeffs * x[:, arrays["fes"] - 1], axis=2)
    out = jnp.zeros((x.shape[0], arrays["n_points"]), dtype=x.dtype)
    out = out.at[:, arrays["inner0"]].set(inner_values, unique_indices=True)
    out = out.at[:, arrays["boundary0"]].set(x[:, arrays["boundary0"]], unique_indices=True)
    return out.at[:, arrays["ghost0"]].set(x[:, arrays["ghost0"]], unique_indices=True)


def level_field_matvec_batched(coeffs, x, static, level_index: int):
    """Compute batched hierarchy-level operator actions."""

    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index)]
    inner_values = jnp.sum(coeffs * x[:, level["fes"] - 1], axis=2)
    out = jnp.zeros((x.shape[0], int(level["n_points"])), dtype=x.dtype)
    out = out.at[:, level["inner0"]].set(inner_values, unique_indices=True)
    out = out.at[:, level["boundary0"]].set(x[:, level["boundary0"]], unique_indices=True)
    return out.at[:, level["ghost0"]].set(x[:, level["ghost0"]], unique_indices=True)


def field_operator_residual_batched(coeffs, x, rhs, static):
    """Return ``A @ x - rhs`` for validation and diagnostics."""

    return field_matvec_batched(coeffs, x, static) - rhs
