"""JAX matrix-free geometric multigrid linear solves."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.experimental.sparse.linalg import spsolve

_DEFAULT_GMG_PRESWEEPS = 5
_DEFAULT_GMG_POSTSWEEPS = 5
_DEFAULT_GMG_COARSEST_SWEEPS = 10

__all__ = [
    "build_field_operator_hierarchy",
    "build_operator_hierarchy_from_components",
    "restrict_field_co_hierarchy",
    "restrict_field_inner_hierarchy",
    "field_operator_residual",
    "solve_field_operator_gmg",
    "solve_field_operator_gmg_batched",
    "solve_field_operator_gmg_vcycle_batched",
]


def build_field_operator_hierarchy(co, xi, lambda_, static):
    """Build per-level matrix-free operators by rediscretizing restricted inputs."""

    co_levels = restrict_field_co_hierarchy(co, static)
    xi_levels = restrict_field_inner_hierarchy(xi, static)
    lambda_levels = restrict_field_inner_hierarchy(lambda_, static)
    return build_operator_hierarchy_from_components(co_levels, xi_levels, lambda_levels, static)


def restrict_field_co_hierarchy(co, static):
    """Restrict full-point field coefficient values through all GMG levels."""

    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", len(levels)))
    level_co = co
    co_levels = []
    for level_index in range(n_levels):
        level = levels[int(level_index)]
        co_levels.append(level_co)
        if level_index == n_levels - 1:
            break
        next_level = levels[int(level_index) + 1]
        level_co = _restrict_to_coarse(level_co, level)
        level_co = _project_boundary_correction(
            level_co,
            next_level,
            boundary_types=jnp.full_like(next_level["boundary_types"], 2),
        )
    return tuple(co_levels)


def restrict_field_inner_hierarchy(values, static):
    """Restrict inner-row field values through all GMG levels."""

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


def build_operator_hierarchy_from_components(co_levels, xi_levels, lambda_levels, static):
    """Assemble matrix-free GMG operators from already restricted components."""

    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", len(levels)))
    operators = []
    for level_index in range(n_levels):
        level_coeffs, level_diag = _assemble_level_operator_coeffs(
            co_levels[int(level_index)],
            xi_levels[int(level_index)],
            lambda_levels[int(level_index)],
            levels[int(level_index)],
        )
        operators.append({"coeffs": level_coeffs, "diag": level_diag})
    return tuple(operators)


def _assemble_level_operator_coeffs(co, xi, lambda_, level: dict[str, object]):
    """Assemble one rediscretized hierarchy-level matrix-free operator."""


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
    diag = diag.at[inner0].set(coeffs[:, 4], unique_indices=True)
    return coeffs, diag


def _field_matvec_matrix_free(coeffs, x, static):
    """Compute ``A @ x`` from 5-point operator coefficients without CSR data."""


    arrays = static.field_solver_arrays
    inner_cols = arrays["fes"] - 1
    inner_values = jnp.sum(coeffs * x[inner_cols], axis=1)
    out = jnp.zeros((arrays["n_points"],), dtype=jnp.float64)
    out = out.at[arrays["inner0"]].set(inner_values, unique_indices=True)
    out = out.at[arrays["boundary0"]].set(x[arrays["boundary0"]], unique_indices=True)
    return out.at[arrays["ghost_positions"] * 0 + arrays["indices"][arrays["ghost_positions"]]].set(
        x[arrays["indices"][arrays["ghost_positions"]]],
        unique_indices=True,
    )


def _level_field_matvec_matrix_free(coeffs, x, static, level_index: int):
    """Compute a hierarchy-level matrix-free operator action."""


    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index)]
    inner_values = jnp.sum(coeffs * x[level["fes"] - 1], axis=1)
    out = jnp.zeros((int(level["n_points"]),), dtype=jnp.float64)
    out = out.at[level["inner0"]].set(inner_values, unique_indices=True)
    out = out.at[level["boundary0"]].set(x[level["boundary0"]], unique_indices=True)
    return out.at[level["ghost0"]].set(x[level["ghost0"]], unique_indices=True)


def _field_matvec_matrix_free_batched(coeffs, x, static):
    """Compute batched finest-level matrix-free operator actions."""

    arrays = static.field_solver_arrays
    inner_cols = arrays["fes"] - 1
    inner_values = jnp.sum(coeffs * x[:, inner_cols], axis=2)
    out = jnp.zeros((x.shape[0], arrays["n_points"]), dtype=x.dtype)
    out = out.at[:, arrays["inner0"]].set(inner_values, unique_indices=True)
    out = out.at[:, arrays["boundary0"]].set(x[:, arrays["boundary0"]], unique_indices=True)
    ghost_rows = arrays["indices"][arrays["ghost_positions"]]
    return out.at[:, ghost_rows].set(x[:, ghost_rows], unique_indices=True)


def _level_field_matvec_matrix_free_batched(coeffs, x, static, level_index: int):
    """Compute batched hierarchy-level matrix-free operator actions."""

    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index)]
    inner_values = jnp.sum(coeffs * x[:, level["fes"] - 1], axis=2)
    out = jnp.zeros((x.shape[0], int(level["n_points"])), dtype=x.dtype)
    out = out.at[:, level["inner0"]].set(inner_values, unique_indices=True)
    out = out.at[:, level["boundary0"]].set(x[:, level["boundary0"]], unique_indices=True)
    return out.at[:, level["ghost0"]].set(x[:, level["ghost0"]], unique_indices=True)


def _field_matvec_matrix_free_dtype(coeffs, x, static, dtype):
    """Compute a matrix-free finest-level operator action in ``dtype``."""

    arrays = static.field_solver_arrays
    coeffs = coeffs.astype(dtype)
    x = x.astype(dtype)
    inner_cols = arrays["fes"] - 1
    inner_values = jnp.sum(coeffs * x[inner_cols], axis=1)
    out = jnp.zeros((arrays["n_points"],), dtype=dtype)
    out = out.at[arrays["inner0"]].set(inner_values, unique_indices=True)
    out = out.at[arrays["boundary0"]].set(x[arrays["boundary0"]], unique_indices=True)
    return out.at[arrays["ghost_positions"] * 0 + arrays["indices"][arrays["ghost_positions"]]].set(
        x[arrays["indices"][arrays["ghost_positions"]]],
        unique_indices=True,
    )


def _level_field_matvec_matrix_free_dtype(coeffs, x, static, level_index: int, dtype):
    """Compute a hierarchy-level operator action in ``dtype``."""

    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index)]
    coeffs = coeffs.astype(dtype)
    x = x.astype(dtype)
    inner_values = jnp.sum(coeffs * x[level["fes"] - 1], axis=1)
    out = jnp.zeros((int(level["n_points"]),), dtype=dtype)
    out = out.at[level["inner0"]].set(inner_values, unique_indices=True)
    out = out.at[level["boundary0"]].set(x[level["boundary0"]], unique_indices=True)
    return out.at[level["ghost0"]].set(x[level["ghost0"]], unique_indices=True)


def solve_field_operator_gmg(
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
    gmg_presweeps: int | None = None,
    gmg_postsweeps: int | None = None,
    gmg_coarsest_sweeps: int | None = None,
):
    """Solve a matrix-free field system with BiCGSTAB and GMG preconditioning."""

    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", 1))
    if n_levels <= 1:
        raise ValueError("n_levels=1 is the direct coarsest solve path and should not call GMG BiCGSTAB")

    def matvec(x):
        return _field_matvec_matrix_free(coeffs, x, static)

    def precondition(x):
        return _gmg_vcycle_preconditioner(
            coeffs,
            x,
            diag,
            static,
            level_operators=level_operators,
            presweeps_override=gmg_presweeps,
            postsweeps_override=gmg_postsweeps,
            coarsest_sweeps_override=gmg_coarsest_sweeps,
        )

    solution, iterations = _bicgstab_while_loop(
        matvec,
        rhs,
        x0=jnp.zeros_like(rhs) if x0 is None else x0,
        tol=float(tol),
        atol=float(atol),
        maxiter=int(maxiter),
        M=precondition,
    )
    residual = matvec(solution) - rhs
    residual_norm = jnp.linalg.norm(residual)
    rhs_norm = jnp.linalg.norm(rhs)
    return solution, {
        "max_residual_norm": residual_norm,
        "max_relative_residual": residual_norm / jnp.maximum(rhs_norm, jnp.asarray(1.0e-300, dtype=jnp.float64)),
        "iterations": iterations,
    }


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
):
    """Solve batched matrix-free field systems with BiCGSTAB and GMG preconditioning."""

    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", 1))
    if n_levels <= 1:
        raise ValueError("n_levels=1 is the direct coarsest solve path and should not call GMG BiCGSTAB")
    if preconditioner_precision not in {"fp64", "fp32"}:
        raise ValueError(
            f"preconditioner_precision={preconditioner_precision!r} is not supported; use 'fp64' or 'fp32'."
        )

    arrays = static.field_solver_arrays
    inner0 = arrays["inner0"]
    boundary_rhs = rhs[:, arrays["boundary0"]]
    boundary_field = _full_field_from_inner_batched(
        jnp.zeros((rhs.shape[0], inner0.shape[0]), dtype=rhs.dtype),
        static,
        boundary_values=boundary_rhs,
    )
    boundary_contribution = _field_matvec_matrix_free_batched(coeffs, boundary_field, static)[:, inner0]
    rhs_inner = rhs[:, inner0] - boundary_contribution
    x0_inner = None if x0 is None else x0[:, inner0]

    def matvec(x):
        full_x = _full_field_from_inner_batched(x, static, boundary_values=None)
        return _field_matvec_matrix_free_batched(coeffs, full_x, static)[:, inner0]

    def precondition(x):
        full_x = _full_field_from_inner_batched(x, static, boundary_values=None)
        if preconditioner_precision == "fp32":
            precond_dtype = jnp.float32
            out = _gmg_vcycle_preconditioner_batched(
                coeffs.astype(precond_dtype),
                full_x.astype(precond_dtype),
                diag.astype(precond_dtype),
                static,
                level_operators=_operator_hierarchy_as_dtype(level_operators, precond_dtype),
                presweeps_override=gmg_presweeps,
                postsweeps_override=gmg_postsweeps,
                coarsest_sweeps_override=gmg_coarsest_sweeps,
            )
            return out[:, inner0].astype(x.dtype)
        return _gmg_vcycle_preconditioner_batched(
            coeffs,
            full_x,
            diag,
            static,
            level_operators=level_operators,
            presweeps_override=gmg_presweeps,
            postsweeps_override=gmg_postsweeps,
            coarsest_sweeps_override=gmg_coarsest_sweeps,
        )[:, inner0]

    solution, iterations = _bicgstab_batched_while_loop(
        matvec,
        rhs_inner,
        x0=jnp.zeros_like(rhs_inner) if x0_inner is None else x0_inner,
        tol=float(tol),
        atol=float(atol),
        maxiter=int(maxiter),
        M=precondition,
    )
    full_solution = _full_field_from_inner_batched(solution, static, boundary_values=boundary_rhs)
    residual = _field_matvec_matrix_free_batched(coeffs, full_solution, static) - rhs
    residual_norm = _batched_norm(residual[:, inner0])
    rhs_norm = _batched_norm(rhs_inner)
    relative_residual = residual_norm / jnp.maximum(rhs_norm, jnp.asarray(1.0e-300, dtype=jnp.float64))
    return full_solution, {
        "max_residual_norm": jnp.max(residual_norm),
        "max_relative_residual": jnp.max(relative_residual),
        "iterations": jnp.max(iterations),
    }


def solve_field_operator_gmg_vcycle_batched(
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
):
    """Solve batched field systems by stationary GMG V-cycle correction iterations."""

    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", 1))
    if n_levels <= 1:
        raise ValueError("n_levels=1 is the direct coarsest solve path and should not call GMG V-cycle iteration")

    def matvec(x):
        return _field_matvec_matrix_free_batched(coeffs, x, static)

    def precondition(x):
        return _gmg_vcycle_preconditioner_batched(coeffs, x, diag, static, level_operators=level_operators)

    solution, iterations = _vcycle_iteration_batched_while_loop(
        matvec,
        rhs,
        x0=jnp.zeros_like(rhs) if x0 is None else x0,
        tol=float(tol),
        atol=float(atol),
        maxiter=int(maxiter),
        M=precondition,
    )
    residual = matvec(solution) - rhs
    residual_norm = _batched_norm(residual)
    rhs_norm = _batched_norm(rhs)
    relative_residual = residual_norm / jnp.maximum(rhs_norm, jnp.asarray(1.0e-300, dtype=jnp.float64))
    return solution, {
        "max_residual_norm": jnp.max(residual_norm),
        "max_relative_residual": jnp.max(relative_residual),
        "iterations": jnp.max(iterations),
    }


def _bicgstab_while_loop(matvec, rhs, *, x0, tol: float, atol: float, maxiter: int, M):
    """BiCGSTAB with a dynamic JAX while-loop convergence test."""

    x = x0
    r = rhs - matvec(x)
    r_hat = r
    zeros = jnp.zeros_like(rhs)
    rho = jnp.asarray(1.0, dtype=rhs.dtype)
    alpha = jnp.asarray(1.0, dtype=rhs.dtype)
    omega = jnp.asarray(1.0, dtype=rhs.dtype)
    v = zeros
    p = zeros
    rhs_norm = jnp.linalg.norm(rhs)
    threshold = jnp.maximum(
        jnp.asarray(float(atol), dtype=rhs.dtype),
        jnp.asarray(float(tol), dtype=rhs.dtype) * rhs_norm,
    )
    residual_norm = jnp.linalg.norm(r)
    eps = jnp.asarray(1.0e-300, dtype=rhs.dtype)

    def keep_going(carry):
        iteration, _x, r, _r_hat, _rho, _alpha, omega, _v, _p, residual_norm = carry
        return (iteration < int(maxiter)) & (residual_norm > threshold) & (jnp.abs(omega) > eps)

    def body(carry):
        iteration, x, r, r_hat, rho_old, alpha_old, omega_old, v_old, p_old, _residual_norm = carry
        rho_new = jnp.vdot(r_hat, r)
        beta = _safe_divide(rho_new, rho_old, eps) * _safe_divide(alpha_old, omega_old, eps)
        p = r + beta * (p_old - omega_old * v_old)
        p_hat = M(p)
        v = matvec(p_hat)
        alpha = _safe_divide(rho_new, jnp.vdot(r_hat, v), eps)
        s = r - alpha * v
        s_hat = M(s)
        t = matvec(s_hat)
        omega = _safe_divide(jnp.vdot(t, s), jnp.vdot(t, t), eps)
        x_next = x + alpha * p_hat + omega * s_hat
        r_next = s - omega * t
        residual_norm = jnp.linalg.norm(r_next)
        return (
            iteration + 1,
            x_next,
            r_next,
            r_hat,
            rho_new,
            alpha,
            omega,
            v,
            p,
            residual_norm,
        )

    initial = (
        jnp.asarray(0, dtype=jnp.int32),
        x,
        r,
        r_hat,
        rho,
        alpha,
        omega,
        v,
        p,
        residual_norm,
    )
    final = jax.lax.while_loop(keep_going, body, initial)
    return final[1], final[0]


def _bicgstab_batched_while_loop(matvec, rhs, *, x0, tol: float, atol: float, maxiter: int, M):
    """Batched BiCGSTAB with per-plane convergence and a shared JAX while-loop."""

    x = x0
    r = rhs - matvec(x)
    r_hat = r
    zeros = jnp.zeros_like(rhs)
    rho = jnp.ones((rhs.shape[0],), dtype=rhs.dtype)
    alpha = jnp.ones((rhs.shape[0],), dtype=rhs.dtype)
    omega = jnp.ones((rhs.shape[0],), dtype=rhs.dtype)
    v = zeros
    p = zeros
    rhs_norm = _batched_norm(rhs)
    threshold = jnp.maximum(
        jnp.asarray(float(atol), dtype=rhs.dtype),
        jnp.asarray(float(tol), dtype=rhs.dtype) * rhs_norm,
    )
    residual_norm = _batched_norm(r)
    eps = jnp.asarray(1.0e-300, dtype=rhs.dtype)
    counts = jnp.zeros((rhs.shape[0],), dtype=jnp.int32)

    def active_mask(residual_norm, omega):
        return (residual_norm > threshold) & (jnp.abs(omega) > eps)

    def keep_going(carry):
        iteration, _x, _r, _r_hat, _rho, _alpha, omega, _v, _p, residual_norm, _counts = carry
        return (iteration < int(maxiter)) & jnp.any(active_mask(residual_norm, omega))

    def choose(mask, new, old):
        return jnp.where(mask[:, None], new, old)

    def choose_scalar(mask, new, old):
        return jnp.where(mask, new, old)

    def body(carry):
        iteration, x, r, r_hat, rho_old, alpha_old, omega_old, v_old, p_old, residual_norm_old, counts = carry
        active = active_mask(residual_norm_old, omega_old)
        rho_new = _batched_vdot(r_hat, r)
        beta = _safe_divide(rho_new, rho_old, eps) * _safe_divide(alpha_old, omega_old, eps)
        p = r + beta[:, None] * (p_old - omega_old[:, None] * v_old)
        p_hat = M(p)
        v = matvec(p_hat)
        alpha_new = _safe_divide(rho_new, _batched_vdot(r_hat, v), eps)
        s = r - alpha_new[:, None] * v
        s_hat = M(s)
        t = matvec(s_hat)
        omega_new = _safe_divide(_batched_vdot(t, s), _batched_vdot(t, t), eps)
        x_next = x + alpha_new[:, None] * p_hat + omega_new[:, None] * s_hat
        r_next = s - omega_new[:, None] * t
        residual_norm = _batched_norm(r_next)
        return (
            iteration + 1,
            choose(active, x_next, x),
            choose(active, r_next, r),
            r_hat,
            choose_scalar(active, rho_new, rho_old),
            choose_scalar(active, alpha_new, alpha_old),
            choose_scalar(active, omega_new, omega_old),
            choose(active, v, v_old),
            choose(active, p, p_old),
            choose_scalar(active, residual_norm, residual_norm_old),
            counts + active.astype(jnp.int32),
        )

    initial = (
        jnp.asarray(0, dtype=jnp.int32),
        x,
        r,
        r_hat,
        rho,
        alpha,
        omega,
        v,
        p,
        residual_norm,
        counts,
    )
    final = jax.lax.while_loop(keep_going, body, initial)
    return final[1], final[10]


def _vcycle_iteration_batched_while_loop(matvec, rhs, *, x0, tol: float, atol: float, maxiter: int, M):
    """Batched stationary iteration using one GMG V-cycle as the correction."""

    x = x0
    r = rhs - matvec(x)
    rhs_norm = _batched_norm(rhs)
    threshold = jnp.maximum(
        jnp.asarray(float(atol), dtype=rhs.dtype),
        jnp.asarray(float(tol), dtype=rhs.dtype) * rhs_norm,
    )
    residual_norm = _batched_norm(r)
    counts = jnp.zeros((rhs.shape[0],), dtype=jnp.int32)

    def active_mask(residual_norm):
        return residual_norm > threshold

    def keep_going(carry):
        iteration, _x, _r, residual_norm, _counts = carry
        return (iteration < int(maxiter)) & jnp.any(active_mask(residual_norm))

    def body(carry):
        iteration, x, r, residual_norm_old, counts = carry
        active = active_mask(residual_norm_old)
        correction = M(r)
        x_next = x + correction
        r_next = rhs - matvec(x_next)
        residual_norm = _batched_norm(r_next)
        return (
            iteration + 1,
            jnp.where(active[:, None], x_next, x),
            jnp.where(active[:, None], r_next, r),
            jnp.where(active, residual_norm, residual_norm_old),
            counts + active.astype(jnp.int32),
        )

    initial = (
        jnp.asarray(0, dtype=jnp.int32),
        x,
        r,
        residual_norm,
        counts,
    )
    final = jax.lax.while_loop(keep_going, body, initial)
    return final[1], final[4]


def _safe_divide(numerator, denominator, eps):
    return numerator / jnp.where(jnp.abs(denominator) > eps, denominator, eps)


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
    return tuple(
        {
            "coeffs": level["coeffs"].astype(dtype),
            "diag": level["diag"].astype(dtype),
        }
        for level in level_operators
    )


def _batched_vdot(a, b):
    return jnp.sum(jnp.conj(a) * b, axis=1)


def _batched_norm(values):
    return jnp.sqrt(jnp.maximum(jnp.real(_batched_vdot(values, values)), 0.0))


def field_operator_residual(coeffs, x, rhs, static):
    """Return the matrix-free residual ``A @ x - rhs`` for audit/diagnostics."""

    return _field_matvec_matrix_free(coeffs, x, static) - rhs


def _restrict_to_coarse(fine_values, level: dict[str, object]):
    """Restrict a fine-level vector with the hierarchy's cell-average map."""


    if "restriction" in level:
        return _csr_matvec(level["restriction"], fine_values)
    coarse_n = int(level["coarse_n_points"])
    fine_to_coarse = level["fine_to_coarse"]
    weights = level["restriction_weights"].astype(fine_values.dtype)
    return jnp.zeros((coarse_n,), dtype=fine_values.dtype).at[fine_to_coarse].add(fine_values * weights)


def _restrict_to_coarse_batched(fine_values, level: dict[str, object]):
    """Restrict batched fine-level vectors with the hierarchy map."""

    if "restriction" in level:
        return _csr_matvec_batched(level["restriction"], fine_values)
    coarse_n = int(level["coarse_n_points"])
    fine_to_coarse = level["fine_to_coarse"]
    weights = level["restriction_weights"].astype(fine_values.dtype)
    return jnp.zeros((fine_values.shape[0], coarse_n), dtype=fine_values.dtype).at[:, fine_to_coarse].add(
        fine_values * weights[None, :]
    )


def _restrict_inner_to_coarse(fine_values, level: dict[str, object], next_level: dict[str, object]):
    """Restrict inner-only data to the next coarse level's inner rows."""


    if "restriction_inner" in level:
        return _csr_matvec(level["restriction_inner"], fine_values)
    coarse_n_inner = int(next_level["inner0"].shape[0])
    fine0 = level["inner_restriction_fine0"]
    coarse0 = level["inner_restriction_coarse0"]
    weights = level["inner_restriction_weights"].astype(fine_values.dtype)
    return jnp.zeros((coarse_n_inner,), dtype=fine_values.dtype).at[coarse0].add(fine_values[fine0] * weights)


def _prolongate_to_fine(coarse_values, level: dict[str, object]):
    """Piecewise-constant prolongation from coarse cells to fine points."""

    if "prolongation" in level:
        return _csr_matvec(level["prolongation"], coarse_values)
    return coarse_values[level["fine_to_coarse"]]


def _prolongate_to_fine_batched(coarse_values, level: dict[str, object]):
    """Piecewise-constant batched prolongation from coarse cells to fine points."""

    if "prolongation" in level:
        return _csr_matvec_batched(level["prolongation"], coarse_values)
    return coarse_values[:, level["fine_to_coarse"]]


def _csr_matvec(csr: dict[str, object], x):
    values = csr["values"].astype(x.dtype) * x[csr["indices"]]
    return jnp.zeros((int(csr["n_rows"]),), dtype=x.dtype).at[csr["row_ids"]].add(values)


def _csr_matvec_batched(csr: dict[str, object], x):
    values = csr["values"].astype(x.dtype)[None, :] * x[:, csr["indices"]]
    return jnp.zeros((x.shape[0], int(csr["n_rows"])), dtype=x.dtype).at[:, csr["row_ids"]].add(values)


def _project_boundary_correction(values, level: dict[str, object], *, boundary_types=None):
    """Apply PAccX-style boundary projection to a prolongated correction."""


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
    projected = jnp.where(boundary_types == 2, upstream_value, jnp.zeros_like(upstream_value))
    return values.at[boundary0].set(projected, unique_indices=True)


def _project_boundary_correction_batched(values, level: dict[str, object], *, boundary_types=None):
    """Apply PAccX-style boundary projection to batched corrections."""

    if int(level.get("n_boundary", 0)) == 0:
        return values
    boundary0 = level["boundary0"]
    if boundary_types is None:
        boundary_types = level["boundary_types"]
    upstream0 = level["boundary_upstream0"]
    upstream1 = level["boundary_upstream1"]
    has_upstream1 = level["boundary_has_upstream1"]
    upstream_value = jnp.where(
        has_upstream1[None, :],
        0.5 * (values[:, upstream0] + values[:, upstream1]),
        values[:, upstream0],
    )
    projected = jnp.where(boundary_types[None, :] == 2, upstream_value, jnp.zeros_like(upstream_value))
    return values.at[:, boundary0].set(projected, unique_indices=True)


def _gmg_vcycle_preconditioner(
    coeffs,
    rhs,
    diag,
    static,
    *,
    level_operators=None,
    presweeps_override: int | None = None,
    postsweeps_override: int | None = None,
    coarsest_sweeps_override: int | None = None,
):
    """One matrix-free GMG V-cycle used as a BiCGSTAB preconditioner."""

    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", len(levels)))
    if n_levels <= 1:
        raise ValueError("GMG V-cycle requires n_levels > 1")
    presweeps = int(
        static.field_solver_arrays.get("gmg_presweeps", _DEFAULT_GMG_PRESWEEPS)
        if presweeps_override is None
        else presweeps_override
    )
    postsweeps = int(
        static.field_solver_arrays.get("gmg_postsweeps", _DEFAULT_GMG_POSTSWEEPS)
        if postsweeps_override is None
        else postsweeps_override
    )

    def restrict_diag(diag_values, level_index: int):
        coarse = _restrict_to_coarse(diag_values, levels[int(level_index)])
        return jnp.where(jnp.abs(coarse) > 1.0e-300, coarse, 1.0)

    def level_diag(diag_values, level_index: int):
        if level_operators is None:
            return restrict_diag(diag_values, int(level_index) - 1)
        return level_operators[int(level_index)]["diag"]

    def vcycle(level_index: int, rhs_values, diag_values):
        x = jnp.zeros_like(rhs_values)
        if int(level_index) == n_levels - 1:
            if level_operators is not None:
                return _level_sparse_direct_solve(
                    level_operators[int(level_index)]["coeffs"],
                    rhs_values,
                    static,
                    int(level_index),
                )
            return _level_weighted_jacobi_smoother(
                coeffs,
                rhs_values,
                diag_values,
                x,
                static,
                int(level_index),
                n_sweeps=int(
                    static.field_solver_arrays.get(
                        "gmg_coarsest_sweeps",
                        _DEFAULT_GMG_COARSEST_SWEEPS,
                    )
                    if coarsest_sweeps_override is None
                    else coarsest_sweeps_override
                ),
                level_operators=level_operators,
            )

        x = _level_weighted_jacobi_smoother(
            coeffs,
            rhs_values,
            diag_values,
            x,
            static,
            int(level_index),
            n_sweeps=presweeps,
            level_operators=level_operators,
        )
        residual = rhs_values - _hierarchy_matvec(
            coeffs,
            static,
            int(level_index),
            x,
            level_operators=level_operators,
        )
        coarse_rhs = _restrict_to_coarse(residual, levels[int(level_index)])
        coarse_diag = level_diag(diag_values, int(level_index) + 1)
        coarse_correction = vcycle(int(level_index) + 1, coarse_rhs, coarse_diag)
        fine_correction = _project_boundary_correction(
            _prolongate_to_fine(coarse_correction, levels[int(level_index)]),
            levels[int(level_index)],
        )
        x = x + fine_correction
        return _level_weighted_jacobi_smoother(
            coeffs,
            rhs_values,
            diag_values,
            x,
            static,
            int(level_index),
            n_sweeps=postsweeps,
            level_operators=level_operators,
        )

    return vcycle(0, rhs, diag)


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
):
    """Batched matrix-free GMG V-cycle used as a BiCGSTAB preconditioner."""

    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", len(levels)))
    if n_levels <= 1:
        raise ValueError("GMG V-cycle requires n_levels > 1")
    presweeps = int(
        static.field_solver_arrays.get("gmg_presweeps", _DEFAULT_GMG_PRESWEEPS)
        if presweeps_override is None
        else presweeps_override
    )
    postsweeps = int(
        static.field_solver_arrays.get("gmg_postsweeps", _DEFAULT_GMG_POSTSWEEPS)
        if postsweeps_override is None
        else postsweeps_override
    )

    def restrict_diag(diag_values, level_index: int):
        coarse = _restrict_to_coarse_batched(diag_values, levels[int(level_index)])
        return jnp.where(jnp.abs(coarse) > 1.0e-300, coarse, 1.0)

    def level_diag(diag_values, level_index: int):
        if level_operators is None:
            return restrict_diag(diag_values, int(level_index) - 1)
        return level_operators[int(level_index)]["diag"]

    def vcycle(level_index: int, rhs_values, diag_values):
        x = jnp.zeros_like(rhs_values)
        if int(level_index) == n_levels - 1:
            if level_operators is not None:
                return _level_sparse_direct_solve_batched(
                    level_operators[int(level_index)]["coeffs"],
                    rhs_values,
                    static,
                    int(level_index),
                )
            return _level_weighted_jacobi_smoother_batched(
                coeffs,
                rhs_values,
                diag_values,
                x,
                static,
                int(level_index),
                n_sweeps=int(
                    static.field_solver_arrays.get(
                        "gmg_coarsest_sweeps",
                        _DEFAULT_GMG_COARSEST_SWEEPS,
                    )
                    if coarsest_sweeps_override is None
                    else coarsest_sweeps_override
                ),
                level_operators=level_operators,
            )

        x = _level_weighted_jacobi_smoother_batched(
            coeffs,
            rhs_values,
            diag_values,
            x,
            static,
            int(level_index),
            n_sweeps=presweeps,
            level_operators=level_operators,
        )
        residual = rhs_values - _hierarchy_matvec_batched(
            coeffs,
            static,
            int(level_index),
            x,
            level_operators=level_operators,
        )
        coarse_rhs = _restrict_to_coarse_batched(residual, levels[int(level_index)])
        coarse_diag = level_diag(diag_values, int(level_index) + 1)
        coarse_correction = vcycle(int(level_index) + 1, coarse_rhs, coarse_diag)
        fine_correction = _project_boundary_correction_batched(
            _prolongate_to_fine_batched(coarse_correction, levels[int(level_index)]),
            levels[int(level_index)],
        )
        x = x + fine_correction
        return _level_weighted_jacobi_smoother_batched(
            coeffs,
            rhs_values,
            diag_values,
            x,
            static,
            int(level_index),
            n_sweeps=postsweeps,
            level_operators=level_operators,
        )

    return vcycle(0, rhs, diag)


def _level_sparse_direct_solve(level_coeffs, rhs, static, level_index: int):
    """Solve one explicit hierarchy-level operator with JAX sparse direct solve."""

    data, indices, indptr = _level_csr_from_coeffs(level_coeffs, static, int(level_index))
    return spsolve(data, indices, indptr, rhs, tol=1.0e-12, reorder=1)


def _level_sparse_direct_solve_batched(level_coeffs, rhs, static, level_index: int):
    """Batched JAX sparse direct solves for an explicit hierarchy-level operator."""

    data, indices, indptr = _level_csr_from_coeffs_batched(level_coeffs, static, int(level_index))

    def solve_one(items):
        row_data, row_rhs = items
        return spsolve(row_data, indices, indptr, row_rhs, tol=1.0e-12, reorder=1)

    return jax.lax.map(solve_one, (data, rhs))


def _level_csr_from_coeffs(level_coeffs, static, level_index: int):
    """Assemble sorted CSR arrays for one rediscretized hierarchy-level operator."""

    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index)]
    n_points = int(level["n_points"])
    inner0 = level["inner0"]
    boundary0 = level["boundary0"]
    ghost0 = level["ghost0"]
    inner_rows = jnp.broadcast_to(inner0[:, None], level_coeffs.shape).reshape(-1)
    inner_cols = (level["fes"] - 1).reshape(-1)
    rows = jnp.concatenate([inner_rows, boundary0, ghost0])
    cols = jnp.concatenate([inner_cols, boundary0, ghost0])
    data = jnp.concatenate(
        [
            level_coeffs.reshape(-1),
            jnp.ones((boundary0.shape[0],), dtype=level_coeffs.dtype),
            jnp.ones((ghost0.shape[0],), dtype=level_coeffs.dtype),
        ]
    )
    order = jnp.argsort(rows.astype(jnp.int64) * jnp.asarray(n_points, dtype=jnp.int64) + cols.astype(jnp.int64))
    sorted_rows = rows[order]
    indptr = jnp.concatenate(
        [
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.cumsum(jnp.bincount(sorted_rows, length=n_points).astype(jnp.int32)),
        ]
    )
    return data[order], cols[order].astype(jnp.int32), indptr


def _level_csr_from_coeffs_batched(level_coeffs, static, level_index: int):
    """Assemble sorted batched CSR data with shared indices/indptr."""

    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index)]
    n_points = int(level["n_points"])
    inner0 = level["inner0"]
    boundary0 = level["boundary0"]
    ghost0 = level["ghost0"]
    batch_size = int(level_coeffs.shape[0])
    inner_rows = jnp.broadcast_to(inner0[:, None], level_coeffs.shape[1:]).reshape(-1)
    inner_cols = (level["fes"] - 1).reshape(-1)
    rows = jnp.concatenate([inner_rows, boundary0, ghost0])
    cols = jnp.concatenate([inner_cols, boundary0, ghost0])
    data = jnp.concatenate(
        [
            level_coeffs.reshape((batch_size, -1)),
            jnp.ones((batch_size, boundary0.shape[0]), dtype=level_coeffs.dtype),
            jnp.ones((batch_size, ghost0.shape[0]), dtype=level_coeffs.dtype),
        ],
        axis=1,
    )
    order = jnp.argsort(rows.astype(jnp.int64) * jnp.asarray(n_points, dtype=jnp.int64) + cols.astype(jnp.int64))
    sorted_rows = rows[order]
    indptr = jnp.concatenate(
        [
            jnp.zeros((1,), dtype=jnp.int32),
            jnp.cumsum(jnp.bincount(sorted_rows, length=n_points).astype(jnp.int32)),
        ]
    )
    return data[:, order], cols[order].astype(jnp.int32), indptr


def _hierarchy_matvec(coeffs, static, level_index: int, x, *, level_operators=None):
    """Matrix-free Galerkin operator action on any hierarchy level."""

    if level_operators is not None:
        return _level_field_matvec_matrix_free(
            level_operators[int(level_index)]["coeffs"],
            x,
            static,
            int(level_index),
        )
    if int(level_index) == 0:
        return _field_matvec_matrix_free(coeffs, x, static)
    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index) - 1]
    fine_x = _prolongate_to_fine(x, level)
    fine_ax = _hierarchy_matvec(coeffs, static, int(level_index) - 1, fine_x)
    return _restrict_to_coarse(fine_ax, level)


def _hierarchy_matvec_batched(coeffs, static, level_index: int, x, *, level_operators=None):
    """Batched matrix-free Galerkin operator action on any hierarchy level."""

    if level_operators is not None:
        return _level_field_matvec_matrix_free_batched(
            level_operators[int(level_index)]["coeffs"],
            x,
            static,
            int(level_index),
        )
    if int(level_index) == 0:
        return _field_matvec_matrix_free_batched(coeffs, x, static)
    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index) - 1]
    fine_x = _prolongate_to_fine_batched(x, level)
    fine_ax = _hierarchy_matvec_batched(coeffs, static, int(level_index) - 1, fine_x)
    return _restrict_to_coarse_batched(fine_ax, level)


def _hierarchy_matvec_smoother(coeffs, static, level_index: int, x, *, level_operators=None, dtype=jnp.float32):
    """Matrix-free hierarchy action used by the low-precision smoother."""

    if level_operators is not None:
        return _level_field_matvec_matrix_free_dtype(
            level_operators[int(level_index)]["coeffs"],
            x,
            static,
            int(level_index),
            dtype,
        )
    if int(level_index) == 0:
        return _field_matvec_matrix_free_dtype(coeffs, x, static, dtype)
    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index) - 1]
    fine_x = _prolongate_to_fine(x.astype(dtype), level)
    fine_ax = _hierarchy_matvec_smoother(
        coeffs,
        static,
        int(level_index) - 1,
        fine_x,
        level_operators=level_operators,
        dtype=dtype,
    )
    return _restrict_to_coarse(fine_ax, level).astype(dtype)


def _level_weighted_jacobi_smoother(
    coeffs,
    rhs,
    diag,
    x,
    static,
    level_index: int,
    *,
    n_sweeps: int,
    level_operators=None,
    omega=2.0 / 3.0,
):
    """Fixed-count weighted-Jacobi smoothing on a hierarchy level."""


    smoother_dtype = jnp.float32
    safe_diag = jnp.where(jnp.abs(diag) > 1.0e-300, diag, 1.0)

    def pin_level0_boundary_and_ghost(values):
        if int(level_index) != 0:
            return values
        arrays = static.field_solver_arrays
        values = values.at[arrays["boundary0"]].set(rhs[arrays["boundary0"]], unique_indices=True)
        ghost_rows = arrays["indices"][arrays["ghost_positions"]]
        return values.at[ghost_rows].set(rhs[ghost_rows], unique_indices=True)

    def sweep(values, _):
        residual = rhs.astype(smoother_dtype) - _hierarchy_matvec_smoother(
            coeffs,
            static,
            int(level_index),
            values.astype(smoother_dtype),
            level_operators=level_operators,
            dtype=smoother_dtype,
        )
        correction = (
            jnp.asarray(omega, dtype=smoother_dtype)
            * residual
            / safe_diag.astype(smoother_dtype)
        )
        values = values + correction.astype(values.dtype)
        return pin_level0_boundary_and_ghost(values), None

    x, _ = jax.lax.scan(sweep, pin_level0_boundary_and_ghost(x), None, length=int(n_sweeps))
    return x


def _hierarchy_matvec_smoother_batched(
    coeffs,
    static,
    level_index: int,
    x,
    *,
    level_operators=None,
    dtype=jnp.float32,
):
    """Batched hierarchy action used by the low-precision smoother."""

    if level_operators is not None:
        return _level_field_matvec_matrix_free_batched(
            level_operators[int(level_index)]["coeffs"].astype(dtype),
            x.astype(dtype),
            static,
            int(level_index),
        )
    if int(level_index) == 0:
        return _field_matvec_matrix_free_batched(coeffs.astype(dtype), x.astype(dtype), static)
    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index) - 1]
    fine_x = _prolongate_to_fine_batched(x.astype(dtype), level)
    fine_ax = _hierarchy_matvec_smoother_batched(
        coeffs,
        static,
        int(level_index) - 1,
        fine_x,
        level_operators=level_operators,
        dtype=dtype,
    )
    return _restrict_to_coarse_batched(fine_ax, level).astype(dtype)


def _level_weighted_jacobi_smoother_batched(
    coeffs,
    rhs,
    diag,
    x,
    static,
    level_index: int,
    *,
    n_sweeps: int,
    level_operators=None,
    omega=2.0 / 3.0,
):
    """Fixed-count batched weighted-Jacobi smoothing on a hierarchy level."""

    if level_operators is not None or int(level_index) == 0:
        level_coeffs = (
            coeffs
            if level_operators is None
            else level_operators[int(level_index)]["coeffs"]
        )
        return _level_inner_weighted_jacobi_smoother_batched(
            level_coeffs,
            rhs,
            diag,
            x,
            static,
            int(level_index),
            n_sweeps=int(n_sweeps),
            omega=omega,
        )

    smoother_dtype = jnp.float32
    safe_diag = jnp.where(jnp.abs(diag) > 1.0e-300, diag, 1.0)

    def pin_level0_boundary_and_ghost(values):
        if int(level_index) != 0:
            return values
        arrays = static.field_solver_arrays
        values = values.at[:, arrays["boundary0"]].set(rhs[:, arrays["boundary0"]], unique_indices=True)
        ghost_rows = arrays["indices"][arrays["ghost_positions"]]
        return values.at[:, ghost_rows].set(rhs[:, ghost_rows], unique_indices=True)

    def sweep(values, _):
        residual = rhs.astype(smoother_dtype) - _hierarchy_matvec_smoother_batched(
            coeffs,
            static,
            int(level_index),
            values.astype(smoother_dtype),
            level_operators=level_operators,
            dtype=smoother_dtype,
        )
        correction = (
            jnp.asarray(omega, dtype=smoother_dtype)
            * residual
            / safe_diag.astype(smoother_dtype)
        )
        values = values + correction.astype(values.dtype)
        return pin_level0_boundary_and_ghost(values), None

    x, _ = jax.lax.scan(sweep, pin_level0_boundary_and_ghost(x), None, length=int(n_sweeps))
    return x


def _level_inner_weighted_jacobi_smoother_batched(
    level_coeffs,
    rhs,
    diag,
    x,
    static,
    level_index: int,
    *,
    n_sweeps: int,
    omega=2.0 / 3.0,
):
    """Batched Jacobi smoother specialized to hierarchy-level inner-row updates."""

    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index)]
    smoother_dtype = jnp.float32
    level_coeffs = level_coeffs.astype(smoother_dtype)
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
        safe_diag_boundary = jnp.where(
            jnp.abs(diag[:, boundary0]) > 1.0e-300,
            diag[:, boundary0],
            1.0,
        )
        boundary_correction = omega_value * (
            rhs[:, boundary0].astype(smoother_dtype) - values[:, boundary0].astype(smoother_dtype)
        ) / safe_diag_boundary.astype(smoother_dtype)
        values = values.at[:, boundary0].add(boundary_correction.astype(values.dtype), unique_indices=True)
        safe_diag_ghost = jnp.where(
            jnp.abs(diag[:, ghost0]) > 1.0e-300,
            diag[:, ghost0],
            1.0,
        )
        ghost_correction = omega_value * (
            rhs[:, ghost0].astype(smoother_dtype) - values[:, ghost0].astype(smoother_dtype)
        ) / safe_diag_ghost.astype(smoother_dtype)
        return values.at[:, ghost0].add(ghost_correction.astype(values.dtype), unique_indices=True)

    def sweep(values, _):
        values_for_stencil = values.astype(smoother_dtype)
        stencil_values = values_for_stencil[:, inner_cols]
        residual_inner = rhs_inner - jnp.sum(level_coeffs * stencil_values, axis=2)
        correction_inner = omega_value * residual_inner / safe_diag_inner
        values = values.at[:, level["inner0"]].add(correction_inner.astype(values.dtype), unique_indices=True)
        return update_boundary_and_ghost(values), None

    x, _ = jax.lax.scan(sweep, update_boundary_and_ghost(x), None, length=int(n_sweeps))
    return x


def _weighted_jacobi_smoother(coeffs, rhs, diag, x, static, *, omega=2.0 / 3.0):
    """One matrix-free weighted-Jacobi smoothing sweep."""


    arrays = static.field_solver_arrays
    safe_diag = jnp.where(jnp.abs(diag) > 1.0e-300, diag, 1.0)
    residual = rhs - _field_matvec_matrix_free(coeffs, x, static)
    x = x.at[arrays["inner0"]].add(
        jnp.asarray(omega, dtype=jnp.float64) * residual[arrays["inner0"]] / safe_diag[arrays["inner0"]],
        unique_indices=True,
    )
    x = x.at[arrays["boundary0"]].set(rhs[arrays["boundary0"]], unique_indices=True)
    ghost_rows = arrays["indices"][arrays["ghost_positions"]]
    return x.at[ghost_rows].set(rhs[ghost_rows], unique_indices=True)
