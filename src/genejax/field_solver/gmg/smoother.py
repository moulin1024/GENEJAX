"""GMG smoothers."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from genejax.field_solver.operators import is_base_lambda_operator
from genejax.model.policies import KernelTuningPolicy


def resolve_smoother_unroll(unroll: int | None = None) -> int:
    if unroll is not None:
        return KernelTuningPolicy(gmg_smoother_unroll=int(unroll)).gmg_smoother_unroll
    return KernelTuningPolicy.from_env().gmg_smoother_unroll


def level_inner_weighted_jacobi_batched(
    level_coeffs,
    rhs,
    diag,
    x,
    static,
    level_index: int,
    *,
    n_sweeps: int,
    omega=2.0 / 3.0,
    unroll: int | None = None,
):
    """Batched Jacobi smoother specialized to hierarchy inner-row updates."""

    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index)]
    smoother_dtype = jnp.float32
    level_coeffs = _operator_as_dtype(level_coeffs, smoother_dtype)
    rhs_inner = rhs[:, level["inner0"]].astype(smoother_dtype)
    safe_diag_inner = jnp.where(
        jnp.abs(diag[:, level["inner0"]]) > 1.0e-300,
        diag[:, level["inner0"]],
        1.0,
    ).astype(smoother_dtype)
    inner_cols = level["fes"] - 1
    omega_value = jnp.asarray(omega, dtype=smoother_dtype)

    def update_boundary_and_ghost(values):
        if int(level_index) == 0:
            values = values.at[:, level["boundary0"]].set(
                rhs[:, level["boundary0"]].astype(values.dtype),
                unique_indices=True,
            )
            return values.at[:, level["ghost0"]].set(
                rhs[:, level["ghost0"]].astype(values.dtype),
                unique_indices=True,
            )
        boundary0 = level["boundary0"]
        ghost0 = level["ghost0"]
        safe_diag_boundary = jnp.where(jnp.abs(diag[:, boundary0]) > 1.0e-300, diag[:, boundary0], 1.0)
        boundary_correction = omega_value * (
            rhs[:, boundary0].astype(smoother_dtype) - values[:, boundary0].astype(smoother_dtype)
        ) / safe_diag_boundary.astype(smoother_dtype)
        values = values.at[:, boundary0].add(boundary_correction.astype(values.dtype), unique_indices=True)
        safe_diag_ghost = jnp.where(jnp.abs(diag[:, ghost0]) > 1.0e-300, diag[:, ghost0], 1.0)
        ghost_correction = omega_value * (
            rhs[:, ghost0].astype(smoother_dtype) - values[:, ghost0].astype(smoother_dtype)
        ) / safe_diag_ghost.astype(smoother_dtype)
        return values.at[:, ghost0].add(ghost_correction.astype(values.dtype), unique_indices=True)

    def sweep(values, _):
        values_for_stencil = values.astype(smoother_dtype)
        residual_inner = rhs_inner - _stencil_inner_values(level_coeffs, values_for_stencil[:, inner_cols])
        correction_inner = omega_value * residual_inner / safe_diag_inner
        values = values.at[:, level["inner0"]].add(correction_inner.astype(values.dtype), unique_indices=True)
        # Level 0 fixes boundary0 and ghost0 directly to rhs once on entry; inner0 is disjoint.
        if int(level_index) == 0:
            return values, None
        return update_boundary_and_ghost(values), None

    # The sweep count and formulas are unchanged; only fixed-loop lowering
    # changes. Bound the unroll factor to the configured small GMG sweeps.
    x, _ = jax.lax.scan(sweep, update_boundary_and_ghost(x), None,
                        length=int(n_sweeps), unroll=resolve_smoother_unroll(unroll))
    return x


def _stencil_inner_values(level_coeffs, stencil_values):
    if is_base_lambda_operator(level_coeffs):
        return jnp.sum(level_coeffs["coeffs_base"] * stencil_values, axis=2) + (
            level_coeffs["lambda"] * stencil_values[:, :, 4]
        )
    return jnp.sum(level_coeffs * stencil_values, axis=2)


def _operator_as_dtype(value, dtype):
    if isinstance(value, dict):
        return {key: _operator_as_dtype(item, dtype) for key, item in value.items()}
    return value.astype(dtype)
