"""JAX field-equation assembly and matrix action."""

from __future__ import annotations

import jax.numpy as jnp
from jax.experimental.sparse.linalg import spsolve

from genejax.numerics.gmg_linear_solves import (
    build_field_operator_hierarchy,
    build_operator_hierarchy_from_components,
    restrict_field_co_hierarchy,
    restrict_field_inner_hierarchy,
)
from genejax.numerics.gmg_linear_solves import (
    solve_field_operator_gmg as _solve_via_numerics,
)
from genejax.numerics.gmg_linear_solves import (
    solve_field_operator_gmg_batched as _solve_batched_via_numerics,
)
from genejax.numerics.gmg_linear_solves import (
    solve_field_operator_gmg_structured_batched as _solve_structured_batched_via_numerics,
    solve_field_operator_gmg_structured_tile_batched as _solve_structured_tile_batched_via_numerics,
)
from genejax.numerics.gmg_linear_solves import (
    solve_field_operator_gmg_vcycle_batched as _solve_vcycle_batched_via_numerics,
)

from .types import JaxSolveDiagnostics, JaxStaticContext


def assemble_field_system(co, xi, lambda_, source, static: JaxStaticContext):
    """Assemble CSR data and RHS for one field equation in JAX.

    The CSR ``indptr``/``indices`` structure is fixed in
    ``static.field_solver_arrays``.  This function fills only the data buffer
    and RHS, matching the host audit assembly path.
    """


    arrays = static.field_solver_arrays
    fes = arrays["fes"]
    co_center = co[fes[:, 4] - 1]
    c0 = co[fes[:, 0] - 1] + co_center
    c1 = co[fes[:, 1] - 1] + co_center
    c2 = co[fes[:, 2] - 1] + co_center
    c3 = co[fes[:, 3] - 1] + co_center
    c4 = -(c0 + c1 + c2 + c3)
    two_h2_inv = 1.0 / (2.0 * arrays["spacing_f"] * arrays["spacing_f"])
    xiv = xi * two_h2_inv
    stencil_values = jnp.stack(
        [
            -xiv * c0,
            -xiv * c1,
            -xiv * c2,
            -xiv * c3,
            -xiv * c4 + lambda_,
        ],
        axis=1,
    )
    inner_values = jnp.take_along_axis(stencil_values, arrays["inner_order"], axis=1)

    data = jnp.zeros((arrays["nnz"],), dtype=jnp.float64)
    data = data.at[arrays["inner_positions"].reshape(-1)].set(inner_values.reshape(-1))
    data = data.at[arrays["boundary_positions"]].set(arrays["boundary_values"])
    data = data.at[arrays["ghost_positions"]].set(1.0)

    rhs = jnp.zeros((arrays["n_points"],), dtype=jnp.float64)
    rhs = rhs.at[arrays["inner0"]].set(source[arrays["inner0"]])
    rhs = rhs.at[arrays["boundary0"]].set(arrays["boundary_rhs"])
    return data, rhs


def assemble_field_operator(co, xi, lambda_, source, static: JaxStaticContext):
    """Assemble matrix-free operator coefficients, RHS, and Jacobi diagonal.

    The returned ``coeffs`` are aligned with ``field_solver_arrays["fes"]``:
    left, right, down, up, center.  Boundary and ghost rows are identity rows.
    """


    arrays = static.field_solver_arrays
    fes = arrays["fes"]
    co_center = co[fes[:, 4] - 1]
    c0 = co[fes[:, 0] - 1] + co_center
    c1 = co[fes[:, 1] - 1] + co_center
    c2 = co[fes[:, 2] - 1] + co_center
    c3 = co[fes[:, 3] - 1] + co_center
    c4 = -(c0 + c1 + c2 + c3)
    two_h2_inv = 1.0 / (2.0 * arrays["spacing_f"] * arrays["spacing_f"])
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

    rhs = jnp.zeros((arrays["n_points"],), dtype=jnp.float64)
    rhs = rhs.at[arrays["inner0"]].set(source[arrays["inner0"]])
    rhs = rhs.at[arrays["boundary0"]].set(arrays["boundary_rhs"])

    diag = jnp.ones((arrays["n_points"],), dtype=jnp.float64)
    diag = diag.at[arrays["inner0"]].set(coeffs[:, 4])
    return coeffs, rhs, diag


def assemble_field_rhs(source, static: JaxStaticContext):
    """Assemble only the RHS for a field equation with the fixed boundary rows."""

    arrays = static.field_solver_arrays
    rhs = jnp.zeros((arrays["n_points"],), dtype=jnp.float64)
    rhs = rhs.at[arrays["inner0"]].set(source[arrays["inner0"]])
    return rhs.at[arrays["boundary0"]].set(arrays["boundary_rhs"])


def assemble_field_operator_hierarchy(co, xi, lambda_, source, static: JaxStaticContext):
    """Assemble finest operator plus rediscretized matrix-free GMG levels."""

    coeffs, rhs, diag = assemble_field_operator(co, xi, lambda_, source, static)
    return coeffs, rhs, diag, build_field_operator_hierarchy(co, xi, lambda_, static)


def assemble_field_operator_hierarchy_from_components(
    co_levels,
    xi_levels,
    lambda_levels,
    source,
    static: JaxStaticContext,
):
    """Assemble finest operator/RHS plus GMG levels from restricted components."""

    levels = build_operator_hierarchy_from_components(co_levels, xi_levels, lambda_levels, static)
    coeffs = levels[0]["coeffs"]
    diag = levels[0]["diag"]
    rhs = assemble_field_rhs(source, static)
    return coeffs, rhs, diag, levels


def restrict_field_co_levels(co, static: JaxStaticContext):
    """Restrict full-point field coefficients through the static GMG hierarchy."""

    return restrict_field_co_hierarchy(co, static)


def restrict_field_inner_levels(values, static: JaxStaticContext):
    """Restrict inner-row field values through the static GMG hierarchy."""

    return restrict_field_inner_hierarchy(values, static)


def field_matvec(data, x, static: JaxStaticContext):
    """Compute ``A @ x`` for the fixed CSR structure in JAX."""


    arrays = static.field_solver_arrays
    products = data * x[arrays["indices"]]
    return jnp.zeros((arrays["n_points"],), dtype=jnp.float64).at[arrays["row_ids"]].add(products)


def solve_assembled_direct(data, rhs, static: JaxStaticContext, *, equation: str):
    """Solve one assembled CSR field system with JAX's sparse direct surrogate."""

    arrays = static.field_solver_arrays
    solution, diagnostics = solve_assembled_direct_arrays(data, rhs, static)
    return solution, {
        "solver": "jax.experimental.sparse.linalg.spsolve",
        "tol": 1.0e-12,
        "reorder": 1,
        "residual_norm": diagnostics.max_residual_norm,
        "relative_residual": diagnostics.max_relative_residual,
        "matrix_n": int(arrays["n_points"]),
        "matrix_nnz": int(arrays["nnz"]),
        "equation": equation,
        "assembly": "jax",
    }


def solve_assembled_direct_arrays(data, rhs, static: JaxStaticContext):
    """Solve one assembled CSR system and return fixed-shape JAX diagnostics."""


    arrays = static.field_solver_arrays
    solution = spsolve(
        data,
        arrays["indices"],
        arrays["indptr"],
        rhs,
        tol=1.0e-12,
        reorder=1,
    )
    residual = field_matvec(data, solution, static) - rhs
    residual_norm = jnp.linalg.norm(residual)
    rhs_norm = jnp.linalg.norm(rhs)
    return solution, JaxSolveDiagnostics(
        max_residual_norm=residual_norm,
        max_relative_residual=residual_norm / jnp.maximum(rhs_norm, jnp.asarray(1.0e-300, dtype=jnp.float64)),
        iterations=jnp.asarray(0, dtype=jnp.int32),
    )


def solve_field_operator_gmg(
    coeffs,
    rhs,
    diag,
    static: JaxStaticContext,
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
    """Solve a matrix-free field system with BiCGSTAB and GMG preconditioning."""

    solution, diagnostics = _solve_via_numerics(
        coeffs,
        rhs,
        diag,
        static,
        level_operators=level_operators,
        x0=x0,
        tol=tol,
        atol=atol,
        maxiter=maxiter,
        preconditioner_precision=preconditioner_precision,
        gmg_presweeps=gmg_presweeps,
        gmg_postsweeps=gmg_postsweeps,
        gmg_coarsest_sweeps=gmg_coarsest_sweeps,
    )
    return solution, JaxSolveDiagnostics(
        max_residual_norm=diagnostics["max_residual_norm"],
        max_relative_residual=diagnostics["max_relative_residual"],
        iterations=diagnostics["iterations"],
    )


def solve_field_operator_gmg_batched(
    coeffs,
    rhs,
    diag,
    static: JaxStaticContext,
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

    solution, diagnostics = _solve_batched_via_numerics(
        coeffs,
        rhs,
        diag,
        static,
        level_operators=level_operators,
        x0=x0,
        tol=tol,
        atol=atol,
        maxiter=maxiter,
        preconditioner_precision=preconditioner_precision,
        gmg_presweeps=gmg_presweeps,
        gmg_postsweeps=gmg_postsweeps,
        gmg_coarsest_sweeps=gmg_coarsest_sweeps,
    )
    return solution, JaxSolveDiagnostics(
        max_residual_norm=diagnostics["max_residual_norm"],
        max_relative_residual=diagnostics["max_relative_residual"],
        iterations=diagnostics["iterations"],
    )


def solve_field_operator_gmg_structured_batched(
    coeffs,
    rhs,
    diag,
    static: JaxStaticContext,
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
    """Solve batched field systems with structured Cartesian GMG kernels."""

    solution, diagnostics = _solve_structured_batched_via_numerics(
        coeffs,
        rhs,
        diag,
        static,
        level_operators=level_operators,
        x0=x0,
        tol=tol,
        atol=atol,
        maxiter=maxiter,
        preconditioner_precision=preconditioner_precision,
        gmg_presweeps=gmg_presweeps,
        gmg_postsweeps=gmg_postsweeps,
        gmg_coarsest_sweeps=gmg_coarsest_sweeps,
    )
    return solution, JaxSolveDiagnostics(
        max_residual_norm=diagnostics["max_residual_norm"],
        max_relative_residual=diagnostics["max_relative_residual"],
        iterations=diagnostics["iterations"],
    )


def solve_field_operator_gmg_structured_tile_batched(
    coeffs,
    rhs,
    diag,
    static: JaxStaticContext,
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
    """Solve batched field systems and return structured Cartesian field tiles."""

    solution, diagnostics = _solve_structured_tile_batched_via_numerics(
        coeffs,
        rhs,
        diag,
        static,
        level_operators=level_operators,
        x0=x0,
        tol=tol,
        atol=atol,
        maxiter=maxiter,
        preconditioner_precision=preconditioner_precision,
        gmg_presweeps=gmg_presweeps,
        gmg_postsweeps=gmg_postsweeps,
        gmg_coarsest_sweeps=gmg_coarsest_sweeps,
    )
    return solution, JaxSolveDiagnostics(
        max_residual_norm=diagnostics["max_residual_norm"],
        max_relative_residual=diagnostics["max_relative_residual"],
        iterations=diagnostics["iterations"],
    )


def solve_field_operator_gmg_vcycle_batched(
    coeffs,
    rhs,
    diag,
    static: JaxStaticContext,
    *,
    level_operators=None,
    x0=None,
    tol: float = 1.0e-10,
    atol: float = 1.0e-12,
    maxiter: int = 200,
):
    """Solve batched field systems by stationary GMG V-cycle correction iterations."""

    solution, diagnostics = _solve_vcycle_batched_via_numerics(
        coeffs,
        rhs,
        diag,
        static,
        level_operators=level_operators,
        x0=x0,
        tol=tol,
        atol=atol,
        maxiter=maxiter,
    )
    return solution, JaxSolveDiagnostics(
        max_residual_norm=diagnostics["max_residual_norm"],
        max_relative_residual=diagnostics["max_relative_residual"],
        iterations=diagnostics["iterations"],
    )
