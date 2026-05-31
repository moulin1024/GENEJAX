"""JAX field-equation assembly and matrix action."""

from __future__ import annotations

import jax.numpy as jnp
from jax.experimental.sparse.linalg import spsolve

from genejax.numerics.gmg_linear_solves import (
    build_field_operator_hierarchy,
    build_operator_hierarchy_from_components,
    restrict_field_co_hierarchy,
    restrict_field_inner_hierarchy,
    compressed_fields_to_structured_tiles,
    structured_tiles_to_compressed_fields,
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
    co = _field_like_to_compressed(co, static)
    source = _field_like_to_compressed(source, static)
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
    if _is_structured_field_like(co, static) or _is_structured_field_like(source, static):
        return _assemble_structured_field_operator(co, xi, lambda_, source, static, arrays["gmg_hierarchy"][0])
    co = _field_like_to_compressed(co, static)
    source = _field_like_to_compressed(source, static)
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
    if _is_structured_field_like(source, static):
        return _assemble_structured_field_rhs(source, static, arrays["gmg_hierarchy"][0])
    source = _field_like_to_compressed(source, static)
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

    if co_levels and _is_structured_field_like(co_levels[0], static):
        levels = _build_structured_operator_hierarchy_from_components(co_levels, xi_levels, lambda_levels, static)
        coeffs = levels[0]["coeffs"]
        diag = levels[0]["diag"]
        rhs = assemble_field_rhs(source, static)
        return coeffs, rhs, diag, levels
    levels = build_operator_hierarchy_from_components(co_levels, xi_levels, lambda_levels, static)
    coeffs = levels[0]["coeffs"]
    diag = levels[0]["diag"]
    rhs = assemble_field_rhs(source, static)
    return coeffs, rhs, diag, levels


def restrict_field_co_levels(co, static: JaxStaticContext):
    """Restrict full-point field coefficients through the static GMG hierarchy."""

    if _is_structured_field_like(co, static):
        return _restrict_structured_field_co_hierarchy(co, static)
    co = _field_like_to_compressed(co, static)
    return restrict_field_co_hierarchy(co, static)


def restrict_field_inner_levels(values, static: JaxStaticContext):
    """Restrict inner-row field values through the static GMG hierarchy."""

    if _is_structured_field_like(values, static):
        compressed = structured_tiles_to_compressed_fields(values[None, ...], static)[0]
        return restrict_field_inner_hierarchy(compressed[static.field_solver_arrays["inner0"]], static)
    values = _field_like_to_compressed(values, static)
    return restrict_field_inner_hierarchy(values, static)


def field_operator_hierarchy_to_structured_tiles(levels, static: JaxStaticContext):
    """Convert a compressed operator hierarchy to solver-native structured tiles."""

    return tuple(
        {
            "coeffs": _operator_coeffs_to_structured_tiles(level["coeffs"], static.field_solver_arrays["gmg_hierarchy"][idx]),
            "diag": _level_values_to_structured_tiles(level["diag"], static.field_solver_arrays["gmg_hierarchy"][idx]),
        }
        for idx, level in enumerate(levels)
    )


def field_operator_to_structured_tiles(coeffs, diag, static: JaxStaticContext, *, level_index: int = 0):
    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index)]
    return (
        _operator_coeffs_to_structured_tiles(coeffs, level),
        _level_values_to_structured_tiles(diag, level),
    )


def _field_like_to_compressed(values, static: JaxStaticContext):
    if values.ndim >= 2 and "gmg_hierarchy" in static.field_solver_arrays:
        structured = static.field_solver_arrays["gmg_hierarchy"][0].get("structured")
        if structured is not None and values.shape[-2:] == (
            int(structured["shape_i"]),
            int(structured["shape_j"]),
        ):
            return structured_tiles_to_compressed_fields(values, static)
    return values


def _is_structured_field_like(values, static: JaxStaticContext) -> bool:
    if values.ndim < 2 or "gmg_hierarchy" not in static.field_solver_arrays:
        return False
    structured = static.field_solver_arrays["gmg_hierarchy"][0].get("structured")
    return structured is not None and values.shape[-2:] == (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
    )


def _assemble_structured_field_operator(co, xi, lambda_, source, static: JaxStaticContext, level):
    co = _as_level_tile(co, static, level)
    source = _as_level_tile(source, static, level)
    structured = level["structured"]
    inner_i = structured["inner_i"]
    inner_j = structured["inner_j"]
    co_center = co[inner_i, inner_j]
    c0 = co[inner_i - 1, inner_j] + co_center
    c1 = co[inner_i + 1, inner_j] + co_center
    c2 = co[inner_i, inner_j - 1] + co_center
    c3 = co[inner_i, inner_j + 1] + co_center
    c4 = -(c0 + c1 + c2 + c3)
    two_h2_inv = 1.0 / (2.0 * level["spacing"] * level["spacing"])
    xiv = xi * two_h2_inv
    inner_coeffs = jnp.stack(
        [
            -xiv * c0,
            -xiv * c1,
            -xiv * c2,
            -xiv * c3,
            -xiv * c4 + lambda_,
        ],
        axis=1,
    )
    coeffs = jnp.zeros(
        (int(structured["shape_i"]), int(structured["shape_j"]), 5),
        dtype=co.dtype,
    )
    coeffs = coeffs.at[inner_i, inner_j, :].set(inner_coeffs, unique_indices=True)
    rhs = _assemble_structured_field_rhs(source, static, level)
    diag = jnp.ones((int(structured["shape_i"]), int(structured["shape_j"])), dtype=co.dtype)
    return coeffs, rhs, diag.at[inner_i, inner_j].set(inner_coeffs[:, 4], unique_indices=True)


def _assemble_structured_field_rhs(source, static: JaxStaticContext, level):
    source = _as_level_tile(source, static, level)
    structured = level["structured"]
    rhs = jnp.zeros(
        (int(structured["shape_i"]), int(structured["shape_j"])),
        dtype=source.dtype,
    )
    rhs = rhs.at[structured["inner_i"], structured["inner_j"]].set(
        source[structured["inner_i"], structured["inner_j"]],
        unique_indices=True,
    )
    return rhs.at[structured["local_i"][level["boundary0"]], structured["local_j"][level["boundary0"]]].set(
        static.field_solver_arrays.get(
            "boundary_rhs",
            jnp.zeros((int(level["boundary0"].shape[0]),), dtype=source.dtype),
        ),
        unique_indices=True,
    )


def _restrict_structured_field_co_hierarchy(co, static: JaxStaticContext):
    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", len(levels)))
    level_co = co
    co_levels = []
    for level_index in range(n_levels):
        level = levels[int(level_index)]
        co_levels.append(_as_level_tile(level_co, static, level))
        if level_index == n_levels - 1:
            break
        next_level = levels[int(level_index) + 1]
        level_co = _restrict_tile_to_coarse(co_levels[-1], level, next_level)
        level_co = _project_tile_boundary_correction(
            level_co,
            next_level,
            boundary_types=jnp.full_like(next_level["boundary_types"], 2),
        )
    return tuple(co_levels)


def _restrict_structured_field_inner_hierarchy(values, static: JaxStaticContext):
    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", len(levels)))
    level_values = values
    value_levels = []
    for level_index in range(n_levels):
        level = levels[int(level_index)]
        level_tile = _as_level_tile(level_values, static, level)
        structured = level["structured"]
        value_levels.append(level_tile[structured["inner_i"], structured["inner_j"]])
        if level_index == n_levels - 1:
            break
        next_level = levels[int(level_index) + 1]
        level_values = _restrict_inner_tile_to_coarse(level_tile, level, next_level)
    return tuple(value_levels)


def _build_structured_operator_hierarchy_from_components(co_levels, xi_levels, lambda_levels, static):
    levels = static.field_solver_arrays["gmg_hierarchy"]
    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", len(levels)))
    operators = []
    for level_index in range(n_levels):
        coeffs, diag = _assemble_structured_level_operator_coeffs(
            co_levels[int(level_index)],
            xi_levels[int(level_index)],
            lambda_levels[int(level_index)],
            static,
            levels[int(level_index)],
        )
        operators.append({"coeffs": coeffs, "diag": diag})
    return tuple(operators)


def _assemble_structured_level_operator_coeffs(co, xi, lambda_, static: JaxStaticContext, level):
    co = _as_level_tile(co, static, level)
    structured = level["structured"]
    inner_i = structured["inner_i"]
    inner_j = structured["inner_j"]
    co_center = co[inner_i, inner_j]
    c0 = co[inner_i - 1, inner_j] + co_center
    c1 = co[inner_i + 1, inner_j] + co_center
    c2 = co[inner_i, inner_j - 1] + co_center
    c3 = co[inner_i, inner_j + 1] + co_center
    c4 = -(c0 + c1 + c2 + c3)
    two_h2_inv = 1.0 / (2.0 * level["spacing"] * level["spacing"])
    xiv = xi * two_h2_inv
    inner_coeffs = jnp.stack(
        [
            -xiv * c0,
            -xiv * c1,
            -xiv * c2,
            -xiv * c3,
            -xiv * c4 + lambda_,
        ],
        axis=1,
    )
    coeffs = jnp.zeros(
        (int(structured["shape_i"]), int(structured["shape_j"]), 5),
        dtype=co.dtype,
    )
    coeffs = coeffs.at[inner_i, inner_j, :].set(inner_coeffs, unique_indices=True)
    diag = jnp.ones((int(structured["shape_i"]), int(structured["shape_j"])), dtype=co.dtype)
    return coeffs, diag.at[inner_i, inner_j].set(inner_coeffs[:, 4], unique_indices=True)


def _as_level_tile(values, static: JaxStaticContext, level):
    structured = level["structured"]
    if values.ndim >= 2 and values.shape[-2:] == (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
    ):
        return values
    if level is static.field_solver_arrays["gmg_hierarchy"][0]:
        return compressed_fields_to_structured_tiles(values, static)
    return _level_values_to_structured_tiles(values, level)


def _level_values_to_structured_tiles(values, level):
    structured = level["structured"]
    if values.ndim >= 2 and values.shape[-2:] == (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
    ):
        return values
    return jnp.zeros(
        (int(structured["shape_i"]), int(structured["shape_j"])),
        dtype=values.dtype,
    ).at[structured["local_i"], structured["local_j"]].set(values, unique_indices=True)


def _operator_coeffs_to_structured_tiles(coeffs, level):
    structured = level["structured"]
    if coeffs.ndim >= 3 and coeffs.shape[-3:] == (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
        5,
    ):
        return coeffs
    return jnp.zeros(
        (int(structured["shape_i"]), int(structured["shape_j"]), 5),
        dtype=coeffs.dtype,
    ).at[structured["inner_i"], structured["inner_j"], :].set(coeffs, unique_indices=True)


def _restrict_tile_to_coarse(fine_tile, fine_level, coarse_level):
    fine_structured = fine_level["structured"]
    coarse_structured = coarse_level["structured"]
    transfer = fine_level["structured_transfer"]
    n_ci = int(coarse_structured["shape_i"])
    n_cj = int(coarse_structured["shape_j"])
    target_i = 2 * n_ci
    target_j = 2 * n_cj
    active_fine = (fine_structured["point_index0"] >= 0).astype(fine_tile.dtype)
    masked = fine_tile * active_fine
    pad_i = max(0, target_i - int(fine_structured["shape_i"]))
    pad_j = max(0, target_j - int(fine_structured["shape_j"]))
    padded = jnp.pad(masked, ((0, pad_i), (0, pad_j)))[:target_i, :target_j]
    total = padded.reshape((n_ci, 2, n_cj, 2)).sum(axis=(1, 3))
    child_count = transfer["coarse_child_count"].astype(fine_tile.dtype)
    return total / jnp.maximum(child_count, jnp.asarray(1.0, dtype=fine_tile.dtype))


def _restrict_inner_tile_to_coarse(fine_tile, fine_level, coarse_level):
    coarse_structured = coarse_level["structured"]
    fine_structured = fine_level["structured"]
    fine_inner = fine_tile[fine_structured["inner_i"], fine_structured["inner_j"]]
    coarse_inner = jnp.zeros((int(coarse_level["inner0"].shape[0]),), dtype=fine_tile.dtype)
    coarse_inner = coarse_inner.at[fine_level["inner_restriction_coarse0"]].add(
        fine_inner[fine_level["inner_restriction_fine0"]] * fine_level["inner_restriction_weights"],
    )
    return jnp.zeros(
        (int(coarse_structured["shape_i"]), int(coarse_structured["shape_j"])),
        dtype=fine_tile.dtype,
    ).at[coarse_structured["inner_i"], coarse_structured["inner_j"]].set(coarse_inner, unique_indices=True)


def _project_tile_boundary_correction(values, level, *, boundary_types):
    structured = level["structured"]
    boundary0 = level["boundary0"]
    if int(level.get("n_boundary", 0)) == 0:
        return values
    bi = structured["local_i"][boundary0]
    bj = structured["local_j"][boundary0]
    upstream0 = level["boundary_upstream0"]
    upstream1 = level["boundary_upstream1"]
    ui0 = structured["local_i"][upstream0]
    uj0 = structured["local_j"][upstream0]
    ui1 = structured["local_i"][upstream1]
    uj1 = structured["local_j"][upstream1]
    upstream_value = jnp.where(
        level["boundary_has_upstream1"],
        0.5 * (values[ui0, uj0] + values[ui1, uj1]),
        values[ui0, uj0],
    )
    projected = jnp.where(boundary_types == 2, upstream_value, jnp.zeros_like(upstream_value))
    return values.at[bi, bj].set(projected, unique_indices=True)


def _empty_level_tile(level):
    structured = level["structured"]
    return jnp.zeros(
        (int(structured["shape_i"]), int(structured["shape_j"])),
        dtype=jnp.float64,
    )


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
