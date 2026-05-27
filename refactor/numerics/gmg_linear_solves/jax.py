"""JAX matrix-free geometric multigrid linear solves."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import bicgstab

__all__ = [
    "build_field_operator_hierarchy",
    "build_operator_hierarchy_from_components",
    "restrict_field_co_hierarchy",
    "restrict_field_inner_hierarchy",
    "field_operator_residual",
    "solve_field_operator_gmg",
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


def solve_field_operator_gmg(
    coeffs,
    rhs,
    diag,
    static,
    *,
    level_operators=None,
    tol: float = 1.0e-10,
    atol: float = 1.0e-12,
    maxiter: int = 200,
):
    """Solve a matrix-free field system with BiCGSTAB and GMG preconditioning."""


    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", 1))
    if n_levels <= 1:
        raise ValueError("n_levels=1 is the direct coarsest solve path and should not call GMG BiCGSTAB")

    def matvec(x):
        return _field_matvec_matrix_free(coeffs, x, static)

    def precondition(x):
        return _gmg_vcycle_preconditioner(coeffs, x, diag, static, level_operators=level_operators)

    solution, _info = bicgstab(
        matvec,
        rhs,
        x0=jnp.zeros_like(rhs),
        tol=float(tol),
        atol=float(atol),
        maxiter=int(maxiter),
        M=precondition,
    )
    residual = matvec(solution) - rhs
    residual_norm = jnp.linalg.norm(residual)
    rhs_norm = jnp.linalg.norm(rhs)
    # Near-zero RHS systems are common in MMS symmetry planes.  Use the solver
    # absolute tolerance as the diagnostic scale floor; otherwise roundoff
    # residuals around 1e-32 can misleadingly report relative residual 1.0.
    residual_scale = jnp.maximum(rhs_norm, jnp.asarray(float(atol), dtype=jnp.float64))
    return solution, {
        "max_residual_norm": residual_norm,
        "max_relative_residual": residual_norm / residual_scale,
    }


def field_operator_residual(coeffs, x, rhs, static):
    """Return the matrix-free residual ``A @ x - rhs`` for audit/diagnostics."""

    return _field_matvec_matrix_free(coeffs, x, static) - rhs


def _restrict_to_coarse(fine_values, level: dict[str, object]):
    """Restrict a fine-level vector with the hierarchy's cell-average map."""


    coarse_n = int(level["coarse_n_points"])
    fine_to_coarse = level["fine_to_coarse"]
    weights = level["restriction_weights"]
    return jnp.zeros((coarse_n,), dtype=fine_values.dtype).at[fine_to_coarse].add(fine_values * weights)


def _restrict_inner_to_coarse(fine_values, level: dict[str, object], next_level: dict[str, object]):
    """Restrict inner-only data to the next coarse level's inner rows."""


    coarse_n_inner = int(next_level["inner0"].shape[0])
    fine0 = level["inner_restriction_fine0"]
    coarse0 = level["inner_restriction_coarse0"]
    weights = level["inner_restriction_weights"]
    return jnp.zeros((coarse_n_inner,), dtype=fine_values.dtype).at[coarse0].add(fine_values[fine0] * weights)


def _prolongate_to_fine(coarse_values, level: dict[str, object]):
    """Piecewise-constant prolongation from coarse cells to fine points."""

    return coarse_values[level["fine_to_coarse"]]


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


def _gmg_vcycle_preconditioner(coeffs, rhs, diag, static, *, level_operators=None):
    """One matrix-free GMG V-cycle used as a BiCGSTAB preconditioner."""


    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", len(levels)))
    if n_levels <= 1:
        raise ValueError("GMG V-cycle requires n_levels > 1")
    presweeps = int(static.field_solver_arrays.get("gmg_presweeps", 2))
    postsweeps = int(static.field_solver_arrays.get("gmg_postsweeps", 2))
    coarsest_sweeps = int(static.field_solver_arrays.get("gmg_coarsest_sweeps", 10))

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
            return _level_weighted_jacobi_smoother(
                coeffs,
                rhs_values,
                diag_values,
                x,
                static,
                int(level_index),
                n_sweeps=coarsest_sweeps,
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


    safe_diag = jnp.where(jnp.abs(diag) > 1.0e-300, diag, 1.0)

    def pin_level0_boundary_and_ghost(values):
        if int(level_index) != 0:
            return values
        arrays = static.field_solver_arrays
        values = values.at[arrays["boundary0"]].set(rhs[arrays["boundary0"]], unique_indices=True)
        ghost_rows = arrays["indices"][arrays["ghost_positions"]]
        return values.at[ghost_rows].set(rhs[ghost_rows], unique_indices=True)

    def sweep(values, _):
        residual = rhs - _hierarchy_matvec(
            coeffs,
            static,
            int(level_index),
            values,
            level_operators=level_operators,
        )
        values = values + jnp.asarray(omega, dtype=jnp.float64) * residual / safe_diag
        return pin_level0_boundary_and_ghost(values), None

    x, _ = jax.lax.scan(sweep, pin_level0_boundary_and_ghost(x), None, length=int(n_sweeps))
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
