"""Field-equation coefficient and hierarchy builders."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from genejax_refactor.field_solver.equations.types import FieldEquationStaticCaches
from genejax_refactor.field_solver.operators import (
    build_operator_base_hierarchy_from_components,
    build_operator_hierarchy_from_components,
)

BND_TYPE_DIRICHLET_ZERO = 1
BND_TYPE_NEUMANN = 2


def field_xi_lambda(
    jacobian,
    not_in_target,
    inner0,
    *,
    equation: str,
    rho_over_l: float,
):
    """Build inner-row ``xi`` and ``lambda`` values for quasineutrality/Ampere."""

    jacobian_inner = jacobian[inner0]
    target = not_in_target[inner0] != 1.0
    if equation == "quasineutrality":
        xi_non_target = 1.0 / jacobian_inner
    elif equation == "ampere":
        xi_non_target = float(rho_over_l) ** 2 / jacobian_inner
    else:
        raise ValueError(f"unknown field equation: {equation!r}")
    return jnp.where(target, 0.0, xi_non_target), jnp.where(target, 1.0, 0.0)


def ohm_xi(jacobian, not_in_target, inner0, *, rho_over_l: float):
    """Build inner-row Ohm-law ``xi`` values."""

    target = not_in_target[inner0] != 1.0
    return jnp.where(target, 0.0, float(rho_over_l) ** 2 / jacobian[inner0])


def build_field_equation_caches(
    jacobian,
    not_in_target,
    static,
    *,
    rho_over_l: float,
) -> FieldEquationStaticCaches:
    """Build static field-equation caches from equilibrium fields and hierarchy."""

    jacobian = jnp.asarray(jacobian, dtype=jnp.float64)
    not_in_target = jnp.asarray(not_in_target, dtype=jnp.float64)
    arrays = static.field_solver_arrays
    inner0 = arrays["inner0"]
    qn_xi, qn_lambda = field_xi_lambda(
        jacobian,
        not_in_target,
        inner0,
        equation="quasineutrality",
        rho_over_l=rho_over_l,
    )
    amp_xi, amp_lambda = field_xi_lambda(
        jacobian,
        not_in_target,
        inner0,
        equation="ampere",
        rho_over_l=rho_over_l,
    )
    ohm_xi_values = ohm_xi(jacobian, not_in_target, inner0, rho_over_l=rho_over_l)

    amp_co_levels = restrict_field_co_levels(jacobian, static)
    amp_xi_levels = restrict_field_inner_levels(amp_xi, static)
    amp_lambda_levels = restrict_field_inner_levels(amp_lambda, static)
    amp_levels = build_operator_hierarchy_from_components(
        amp_co_levels,
        amp_xi_levels,
        amp_lambda_levels,
        static,
    )
    ohm_co_levels = restrict_field_co_levels(jacobian, static)
    ohm_xi_levels = restrict_field_inner_levels(ohm_xi_values, static)
    return FieldEquationStaticCaches(
        quasineutrality={
            "xi_levels": restrict_field_inner_levels(qn_xi, static),
            "lambda_levels": restrict_field_inner_levels(qn_lambda, static),
        },
        ampere={
            "coeffs": amp_levels[0]["coeffs"],
            "diag": amp_levels[0]["diag"],
            "levels": amp_levels,
        },
        ohm={
            "co_levels": ohm_co_levels,
            "xi_levels": ohm_xi_levels,
            "base_levels": build_operator_base_hierarchy_from_components(
                ohm_co_levels,
                ohm_xi_levels,
                static,
            ),
        },
    )


def restrict_field_co_levels(values, static) -> tuple[object, ...]:
    """Restrict full-point coefficient values through all GMG levels."""

    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", len(levels)))
    level_values = values
    value_levels = []
    for level_index in range(n_levels):
        level = levels[int(level_index)]
        value_levels.append(level_values)
        if level_index == n_levels - 1:
            break
        next_level = levels[int(level_index) + 1]
        level_values = _restrict_to_coarse(level_values, level)
        level_values = _project_boundary_correction(
            level_values,
            next_level,
            boundary_types=jnp.full_like(next_level["boundary_types"], BND_TYPE_NEUMANN),
        )
    return tuple(value_levels)


def restrict_field_inner_levels(values, static) -> tuple[object, ...]:
    """Restrict inner-row values through all GMG levels."""

    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", len(levels)))
    level_values = values
    value_levels = []
    for level_index in range(n_levels):
        value_levels.append(level_values)
        if level_index == n_levels - 1:
            break
        level = levels[int(level_index)]
        next_level = levels[int(level_index) + 1]
        level_values = _restrict_inner_to_coarse(level_values, level, next_level)
    return tuple(value_levels)


def _restrict_to_coarse(values, level: dict[str, Any]):
    if "restriction" in level:
        return _csr_matvec(level["restriction"], values)
    coarse_n = int(level["coarse_n_points"])
    fine_to_coarse = level["fine_to_coarse"]
    weights = level["restriction_weights"].astype(values.dtype)
    return jnp.zeros((coarse_n,), dtype=values.dtype).at[fine_to_coarse].add(values * weights)


def _restrict_inner_to_coarse(values, level: dict[str, Any], next_level: dict[str, Any]):
    if "restriction_inner" in level:
        return _csr_matvec(level["restriction_inner"], values)
    coarse_n_inner = int(next_level["inner0"].shape[0])
    fine0 = level["inner_restriction_fine0"]
    coarse0 = level["inner_restriction_coarse0"]
    weights = level["inner_restriction_weights"].astype(values.dtype)
    return jnp.zeros((coarse_n_inner,), dtype=values.dtype).at[coarse0].add(values[fine0] * weights)


def _project_boundary_correction(values, level: dict[str, Any], *, boundary_types=None):
    if int(level.get("n_boundary", 0)) == 0:
        return values
    boundary0 = level["boundary0"]
    if boundary_types is None:
        boundary_types = level["boundary_types"]
    upstream0 = level["boundary_upstream0"]
    upstream1 = level["boundary_upstream1"]
    has_upstream1 = level["boundary_has_upstream1"]
    upstream_value = jnp.where(
        has_upstream1,
        0.5 * (values[upstream0] + values[upstream1]),
        values[upstream0],
    )
    projected = jnp.where(boundary_types == BND_TYPE_NEUMANN, upstream_value, jnp.zeros_like(upstream_value))
    return values.at[boundary0].set(projected, unique_indices=True)


def _csr_matvec(csr: dict[str, Any], values):
    weighted = csr["values"].astype(values.dtype) * values[csr["indices"]]
    return jnp.zeros((int(csr["n_rows"]),), dtype=values.dtype).at[csr["row_ids"]].add(weighted)


def host_field_xi_lambda(
    jacobian: np.ndarray,
    not_in_target: np.ndarray,
    levels: tuple[dict[str, Any], ...],
    *,
    equation: str,
    rho_over_l: float,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy oracle version of ``field_xi_lambda`` for host-side validation."""

    inner0 = np.asarray(levels[0]["inner0"], dtype=np.int32)
    jacobian_inner = np.asarray(jacobian, dtype=np.float64)[inner0]
    target = np.asarray(not_in_target, dtype=np.float64)[inner0] != 1.0
    if equation == "quasineutrality":
        xi_non_target = 1.0 / jacobian_inner
    elif equation == "ampere":
        xi_non_target = float(rho_over_l) ** 2 / jacobian_inner
    else:
        raise ValueError(f"unknown field equation: {equation!r}")
    return np.where(target, 0.0, xi_non_target), np.where(target, 1.0, 0.0)


def host_ohm_xi(
    jacobian: np.ndarray,
    not_in_target: np.ndarray,
    levels: tuple[dict[str, Any], ...],
    *,
    rho_over_l: float,
) -> np.ndarray:
    """NumPy oracle version of ``ohm_xi`` for host-side validation."""

    inner0 = np.asarray(levels[0]["inner0"], dtype=np.int32)
    target = np.asarray(not_in_target, dtype=np.float64)[inner0] != 1.0
    return np.where(target, 0.0, float(rho_over_l) ** 2 / np.asarray(jacobian, dtype=np.float64)[inner0])
