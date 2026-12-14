"""Field-equation coefficient and hierarchy builders."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from genejax.field_solver.equations.types import FieldEquationStaticCaches
from genejax.field_solver.operators import (
    build_operator_base_hierarchy_from_components,
    build_operator_hierarchy_from_components,
)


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
    """Return finest-level full-point coefficient tuple for single-level field solves."""

    del static
    return (values,)


def restrict_field_inner_levels(values, static) -> tuple[object, ...]:
    """Return finest-level inner-row coefficient tuple for single-level field solves."""

    del static
    return (values,)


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
