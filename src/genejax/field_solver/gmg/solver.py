"""Batched matrix-free GMG field solver."""

from __future__ import annotations

import jax.numpy as jnp

from genejax.field_solver.gmg.krylov import (
    batched_norm,
    bicgstab_batched,
)
from genejax.field_solver.gmg.smoother import level_inner_weighted_jacobi_batched
from genejax.field_solver.gmg.transfer import (
    project_boundary_correction_batched,
    prolongate_to_fine_batched,
    restrict_residual_to_coarse_batched,
)
from genejax.field_solver.operators import field_matvec_batched, level_field_matvec_batched


def solve_field_operator_gmg_batched(
    coeffs,
    rhs,
    diag,
    static,
    *,
    level_operators=None,
    x0=None,
    tol: float = 1.0e-10,
    atol: float = 1.0e-12,
    maxiter: int = 200,
    preconditioner_precision: str = "fp32",
    gmg_presweeps: int | None = None,
    gmg_postsweeps: int | None = None,
    gmg_coarsest_sweeps: int | None = None,
    smoother_unroll: int | None = None,
):
    """Solve batched field systems with BiCGSTAB preconditioned by GMG."""

    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", 1))
    if n_levels <= 1:
        raise ValueError("GMG solve requires n_levels > 1")
    if preconditioner_precision not in {"fp32", "fp64"}:
        raise ValueError(
            f"preconditioner_precision={preconditioner_precision!r} is not supported; use 'fp32' or 'fp64'."
        )

    arrays = static.field_solver_arrays
    inner0 = arrays["inner0"]
    boundary_rhs = rhs[:, arrays["boundary0"]]
    boundary_field = _full_field_from_inner_batched(
        jnp.zeros((rhs.shape[0], inner0.shape[0]), dtype=rhs.dtype),
        static,
        boundary_values=boundary_rhs,
    )
    boundary_contribution = field_matvec_batched(coeffs, boundary_field, static)[:, inner0]
    rhs_inner = rhs[:, inner0] - boundary_contribution
    x0_inner = None if x0 is None else x0[:, inner0]
    if preconditioner_precision == "fp64":
        preconditioner_coeffs = coeffs
        preconditioner_diag = diag
        preconditioner_level_operators = level_operators
    else:
        preconditioner_coeffs = _operator_as_dtype(coeffs, jnp.float32)
        preconditioner_diag = diag.astype(jnp.float32)
        preconditioner_level_operators = _operator_hierarchy_as_dtype(level_operators, jnp.float32)

    def matvec(x):
        full_x = _full_field_from_inner_batched(x, static, boundary_values=None)
        return field_matvec_batched(coeffs, full_x, static)[:, inner0]

    def preconditioner(x):
        full_x = _full_field_from_inner_batched(x, static, boundary_values=None)
        if preconditioner_precision == "fp32":
            full_x = full_x.astype(jnp.float32)
        preconditioned = _gmg_vcycle_preconditioner_batched(
            preconditioner_coeffs,
            full_x,
            preconditioner_diag,
            static,
            level_operators=preconditioner_level_operators,
            presweeps_override=gmg_presweeps,
            postsweeps_override=gmg_postsweeps,
            coarsest_sweeps_override=gmg_coarsest_sweeps,
            smoother_unroll=smoother_unroll,
        )[:, inner0]
        return preconditioned.astype(x.dtype) if preconditioner_precision == "fp32" else preconditioned

    x0_value = jnp.zeros_like(rhs_inner) if x0_inner is None else x0_inner
    solution, iterations = bicgstab_batched(
        matvec,
        rhs_inner,
        x0=x0_value,
        tol=float(tol),
        atol=float(atol),
        maxiter=int(maxiter),
        preconditioner=preconditioner,
    )
    full_solution = _full_field_from_inner_batched(solution, static, boundary_values=boundary_rhs)
    residual = field_matvec_batched(coeffs, full_solution, static) - rhs
    residual_norm = batched_norm(residual[:, inner0])
    rhs_norm = batched_norm(rhs_inner)
    relative_residual = residual_norm / jnp.maximum(rhs_norm, jnp.asarray(1.0e-300, dtype=jnp.float64))
    return full_solution, {
        "max_residual_norm": jnp.max(residual_norm),
        "max_relative_residual": jnp.max(relative_residual),
        "iterations": jnp.max(iterations),
    }


def _gmg_vcycle_preconditioner_batched(
    coeffs,
    rhs,
    diag,
    static,
    *,
    level_operators=None,
    presweeps_override: int | None = None,
    postsweeps_override: int | None = None,
    coarsest_sweeps_override: int | None = None,
    smoother_unroll: int | None = None,
):
    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", len(levels)))
    presweeps = int(static.field_solver_arrays.get("gmg_presweeps", 2) if presweeps_override is None else presweeps_override)
    postsweeps = int(static.field_solver_arrays.get("gmg_postsweeps", 2) if postsweeps_override is None else postsweeps_override)
    coarse_sweeps = int(
        static.field_solver_arrays.get("gmg_coarsest_sweeps", 10)
        if coarsest_sweeps_override is None
        else coarsest_sweeps_override
    )

    def level_diag(level_index: int):
        if level_operators is None:
            raise ValueError("rediscretized level_operators are required for solver GMG")
        return level_operators[int(level_index)]["diag"]

    def vcycle(level_index: int, rhs_values, diag_values):
        x = jnp.zeros_like(rhs_values)
        coeff_values = (
            coeffs
            if int(level_index) == 0 and level_operators is None
            else _level_operator_coeffs(level_operators[int(level_index)])
        )
        if int(level_index) == n_levels - 1:
            return level_inner_weighted_jacobi_batched(
                coeff_values,
                rhs_values,
                diag_values,
                x,
                static,
                int(level_index),
                n_sweeps=coarse_sweeps,
                unroll=smoother_unroll,
            )

        x = level_inner_weighted_jacobi_batched(
            coeff_values,
            rhs_values,
            diag_values,
            x,
            static,
            int(level_index),
            n_sweeps=presweeps,
            unroll=smoother_unroll,
        )
        residual = rhs_values - _hierarchy_matvec_batched(static, int(level_index), x, level_operators=level_operators)
        coarse_rhs = restrict_residual_to_coarse_batched(
            residual,
            levels[int(level_index)],
            levels[int(level_index) + 1],
        )
        coarse_correction = vcycle(int(level_index) + 1, coarse_rhs, level_diag(int(level_index) + 1))
        fine_correction = project_boundary_correction_batched(
            prolongate_to_fine_batched(coarse_correction, levels[int(level_index)]),
            levels[int(level_index)],
        )
        x = x + fine_correction
        return level_inner_weighted_jacobi_batched(
            coeff_values,
            rhs_values,
            diag_values,
            x,
            static,
            int(level_index),
            n_sweeps=postsweeps,
            unroll=smoother_unroll,
        )

    return vcycle(0, rhs, diag)


def _hierarchy_matvec_batched(static, level_index: int, x, *, level_operators):
    return level_field_matvec_batched(_level_operator_coeffs(level_operators[int(level_index)]), x, static, int(level_index))


def _full_field_from_inner_batched(inner_values, static, *, boundary_values):
    arrays = static.field_solver_arrays
    out = jnp.zeros((inner_values.shape[0], arrays["n_points"]), dtype=inner_values.dtype)
    out = out.at[:, arrays["inner0"]].set(inner_values, unique_indices=True)
    if boundary_values is not None:
        out = out.at[:, arrays["boundary0"]].set(boundary_values.astype(inner_values.dtype), unique_indices=True)
    if "ghost0" in arrays:
        ghost_targets = arrays["indices"][arrays["ghost_positions"]]
        out = out.at[:, arrays["ghost0"]].set(out[:, ghost_targets], unique_indices=True)
    return out


def _operator_hierarchy_as_dtype(level_operators, dtype):
    if level_operators is None:
        return None
    return tuple({key: _operator_as_dtype(value, dtype) for key, value in level.items()} for level in level_operators)


def _level_operator_coeffs(level: dict[str, object]):
    if "coeffs" in level:
        return level["coeffs"]
    return {"coeffs_base": level["coeffs_base"], "lambda": level["lambda"]}


def _operator_as_dtype(value, dtype):
    if isinstance(value, dict):
        return {key: _operator_as_dtype(item, dtype) for key, item in value.items()}
    return value.astype(dtype)
