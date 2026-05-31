"""Structured-grid JAX GMG field solves.

This module keeps the public compressed-vector interface used by the current
runtime, but applies hierarchy matvec/transfer operations through dense
Cartesian sidecar metadata when available.  It is intentionally a separate
backend from ``jax_gmg`` so the legacy compressed/CSR path remains unchanged.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .jax import (
    _DEFAULT_GMG_COARSEST_SWEEPS,
    _DEFAULT_GMG_POSTSWEEPS,
    _DEFAULT_GMG_PRESWEEPS,
    _batched_norm,
    _bicgstab_batched_while_loop,
    _field_matvec_matrix_free_batched,
    _level_field_matvec_matrix_free_batched,
    _operator_hierarchy_as_dtype,
)


def solve_field_operator_gmg_structured_batched(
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
    """Compatibility wrapper for compressed inputs.

    The performance path is ``solve_field_operator_gmg_structured_tile_batched``,
    which expects tile-resident systems.  This wrapper exists for legacy callers
    that still assemble compressed field systems.
    """

    if level_operators is None:
        raise ValueError("jax_gmg_structured requires rediscretized level_operators")
    _require_structured_hierarchy(static)
    levels = static.field_solver_arrays["gmg_hierarchy"]
    dense_levels = _level_operators_to_dense(level_operators, static)
    finest_structured = levels[0]["structured"]
    rhs_dense = _field_values_to_dense_batched(rhs, finest_structured)
    diag_dense = _field_values_to_dense_batched(diag, finest_structured)
    coeffs_dense = _coeffs_to_dense_batched(coeffs, levels[0])
    x0_dense = None if x0 is None else _field_guess_to_dense_batched(x0, finest_structured)
    solution_dense, diagnostics = solve_field_operator_gmg_structured_tile_batched(
        coeffs_dense,
        rhs_dense,
        diag_dense,
        static,
        level_operators=dense_levels,
        x0=x0_dense,
        tol=tol,
        atol=atol,
        maxiter=maxiter,
        preconditioner_precision=preconditioner_precision,
        gmg_presweeps=gmg_presweeps,
        gmg_postsweeps=gmg_postsweeps,
        gmg_coarsest_sweeps=gmg_coarsest_sweeps,
    )
    return _dense_to_compressed_batched(
        solution_dense,
        finest_structured,
    ), diagnostics


def solve_field_operator_gmg_structured_tile_batched(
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
    """Solve tile-resident batched field systems and return tile solutions."""

    n_levels = int(static.field_solver_arrays.get("gmg_n_levels", 1))
    if n_levels <= 1:
        raise ValueError("n_levels=1 is the direct coarsest solve path and should not call structured GMG")
    if preconditioner_precision not in {"fp64", "fp32"}:
        raise ValueError(
            f"preconditioner_precision={preconditioner_precision!r} is not supported; use 'fp64' or 'fp32'."
        )
    if level_operators is None:
        raise ValueError("jax_gmg_structured requires rediscretized level_operators")
    _require_structured_hierarchy(static)

    dense_levels = _require_dense_level_operators(level_operators, static)
    finest_structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    _require_dense_coeff_batch(coeffs, finest_structured, name="coeffs")
    rhs_dense = _require_dense_field_batch(rhs, finest_structured, name="rhs")
    diag_dense = _require_dense_field_batch(diag, finest_structured, name="diag")
    x0_dense = None if x0 is None else _require_dense_field_batch(x0, finest_structured, name="x0")
    rhs_flat = _dense_to_flat(rhs_dense)
    x0_flat = None if x0_dense is None else _dense_to_flat(x0_dense)
    finest_shape = rhs_dense.shape[1:]
    precond_levels = dense_levels
    precond_diag = diag_dense
    if preconditioner_precision == "fp32":
        precond_levels = _require_dense_level_operators(_operator_hierarchy_as_dtype(level_operators, jnp.float32), static)
        precond_diag = diag_dense.astype(jnp.float32)

    def matvec(x):
        x_dense = _flat_to_dense(x, finest_shape)
        return _dense_to_flat(_dense_level_matvec(dense_levels[0]["coeffs"], x_dense, dense_levels[0]["level"]))

    def precondition(x):
        x_dense = _flat_to_dense(x, finest_shape)
        if preconditioner_precision == "fp32":
            out = _dense_gmg_vcycle_preconditioner(
                x_dense.astype(jnp.float32),
                precond_diag,
                precond_levels,
                static,
                presweeps_override=gmg_presweeps,
                postsweeps_override=gmg_postsweeps,
                coarsest_sweeps_override=gmg_coarsest_sweeps,
            )
            return _dense_to_flat(out).astype(x.dtype)
        return _dense_to_flat(_dense_gmg_vcycle_preconditioner(
            x_dense,
            precond_diag,
            precond_levels,
            static,
            presweeps_override=gmg_presweeps,
            postsweeps_override=gmg_postsweeps,
            coarsest_sweeps_override=gmg_coarsest_sweeps,
        ))

    solution, iterations = _bicgstab_batched_while_loop(
        matvec,
        rhs_flat,
        x0=jnp.zeros_like(rhs_flat) if x0_flat is None else x0_flat,
        tol=float(tol),
        atol=float(atol),
        maxiter=int(maxiter),
        M=precondition,
    )
    solution_dense = _flat_to_dense(solution, finest_shape)
    residual_dense = _flat_to_dense(matvec(solution), finest_shape) - rhs_dense
    structured = dense_levels[0]["level"]["structured"]
    residual_norm = _batched_norm(residual_dense[:, structured["inner_i"], structured["inner_j"]])
    rhs_norm = _batched_norm(rhs_dense[:, structured["inner_i"], structured["inner_j"]])
    relative_residual = residual_norm / jnp.maximum(rhs_norm, jnp.asarray(1.0e-300, dtype=jnp.float64))
    return solution_dense, {
        "max_residual_norm": jnp.max(residual_norm),
        "max_relative_residual": jnp.max(relative_residual),
        "iterations": jnp.max(iterations),
    }


def _dense_gmg_vcycle_preconditioner(
    rhs,
    diag,
    dense_levels,
    static,
    *,
    presweeps_override: int | None = None,
    postsweeps_override: int | None = None,
    coarsest_sweeps_override: int | None = None,
):
    n_levels = len(dense_levels)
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

    def level_diag(diag_values, level_index: int):
        if int(level_index) == 0:
            return diag_values
        return dense_levels[int(level_index)]["diag"].astype(diag_values.dtype)

    def vcycle(level_index: int, rhs_values, diag_values):
        x = jnp.zeros_like(rhs_values)
        if int(level_index) == n_levels - 1:
            return _dense_weighted_jacobi_smoother(
                dense_levels[int(level_index)]["coeffs"],
                rhs_values,
                diag_values,
                x,
                dense_levels[int(level_index)]["level"],
                n_sweeps=int(
                    static.field_solver_arrays.get(
                        "gmg_coarsest_sweeps",
                        _DEFAULT_GMG_COARSEST_SWEEPS,
                    )
                    if coarsest_sweeps_override is None
                    else coarsest_sweeps_override
                ),
            )
        x = _dense_weighted_jacobi_smoother(
            dense_levels[int(level_index)]["coeffs"],
            rhs_values,
            diag_values,
            x,
            dense_levels[int(level_index)]["level"],
            n_sweeps=presweeps,
        )
        residual = rhs_values - _dense_level_matvec(
            dense_levels[int(level_index)]["coeffs"],
            x,
            dense_levels[int(level_index)]["level"],
        )
        coarse_rhs = _dense_restrict_to_coarse(
            residual,
            dense_levels[int(level_index)]["level"],
            dense_levels[int(level_index) + 1]["level"],
        )
        coarse_diag = level_diag(diag_values, int(level_index) + 1)
        coarse_correction = vcycle(int(level_index) + 1, coarse_rhs, coarse_diag)
        fine_correction = _dense_project_boundary_correction(
            _dense_prolongate_to_fine(coarse_correction, dense_levels[int(level_index)]["level"]),
            dense_levels[int(level_index)]["level"],
        )
        x = x + fine_correction
        return _dense_weighted_jacobi_smoother(
            dense_levels[int(level_index)]["coeffs"],
            rhs_values,
            diag_values,
            x,
            dense_levels[int(level_index)]["level"],
            n_sweeps=postsweeps,
        )

    return vcycle(0, rhs, diag)


def _level_operators_to_dense(level_operators, static):
    levels = static.field_solver_arrays["gmg_hierarchy"]
    return tuple(
        {
            "level": level,
            "coeffs": _coeffs_to_dense_batched(operator["coeffs"], level),
            "diag": _field_values_to_dense_batched(operator["diag"], level["structured"]),
        }
        for level, operator in zip(levels, level_operators, strict=True)
    )


def _require_dense_level_operators(level_operators, static):
    levels = static.field_solver_arrays["gmg_hierarchy"]
    out = []
    for level_index, (level, operator) in enumerate(zip(levels, level_operators, strict=True)):
        structured = level["structured"]
        out.append(
            {
                "level": level,
                "coeffs": _require_dense_coeff_batch(
                    operator["coeffs"],
                    structured,
                    name=f"level_operators[{level_index}]['coeffs']",
                ),
                "diag": _require_dense_field_batch(
                    operator["diag"],
                    structured,
                    name=f"level_operators[{level_index}]['diag']",
                ),
            }
        )
    return tuple(out)


def _coeffs_to_dense_batched(coeffs, level):
    structured = level["structured"]
    if coeffs.ndim >= 4 and coeffs.shape[-3:] == (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
        5,
    ):
        return coeffs
    return jnp.zeros(
        (
            coeffs.shape[0],
            int(structured["shape_i"]),
            int(structured["shape_j"]),
            5,
        ),
        dtype=coeffs.dtype,
    ).at[:, structured["inner_i"], structured["inner_j"], :].set(coeffs, unique_indices=True)


def _require_dense_coeff_batch(coeffs, structured, *, name: str):
    expected = (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
        5,
    )
    if coeffs.ndim >= 4 and coeffs.shape[-3:] == expected:
        return coeffs
    raise ValueError(
        f"jax_gmg_structured tile solver expects {name} to be tile-resident with "
        f"trailing shape {expected}; got {tuple(coeffs.shape)}."
    )


def _require_dense_field_batch(values, structured, *, name: str):
    expected = (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
    )
    if values.ndim >= 3 and values.shape[-2:] == expected:
        return values
    raise ValueError(
        f"jax_gmg_structured tile solver expects {name} to be tile-resident with "
        f"trailing shape {expected}; got {tuple(values.shape)}."
    )


def _field_values_to_dense_batched(values, structured):
    if values.ndim >= 3 and values.shape[-2:] == (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
    ):
        return values
    return _compressed_to_dense_batched(values, structured)


def _dense_level_matvec(coeffs_dense, x_dense, level):
    structured = level["structured"]
    left = jnp.pad(x_dense, ((0, 0), (1, 0), (0, 0)))[:, :-1, :]
    right = jnp.pad(x_dense, ((0, 0), (0, 1), (0, 0)))[:, 1:, :]
    down = jnp.pad(x_dense, ((0, 0), (0, 0), (1, 0)))[:, :, :-1]
    up = jnp.pad(x_dense, ((0, 0), (0, 0), (0, 1)))[:, :, 1:]
    out = (
        coeffs_dense[..., 0] * left
        + coeffs_dense[..., 1] * right
        + coeffs_dense[..., 2] * down
        + coeffs_dense[..., 3] * up
        + coeffs_dense[..., 4] * x_dense
    )
    local_i = structured["local_i"]
    local_j = structured["local_j"]
    boundary0 = level["boundary0"]
    ghost0 = level["ghost0"]
    out = out.at[:, local_i[boundary0], local_j[boundary0]].set(
        x_dense[:, local_i[boundary0], local_j[boundary0]],
        unique_indices=True,
    )
    return out.at[:, local_i[ghost0], local_j[ghost0]].set(
        x_dense[:, local_i[ghost0], local_j[ghost0]],
        unique_indices=True,
    )


def _dense_weighted_jacobi_smoother(coeffs_dense, rhs_dense, diag_dense, x_dense, level, *, n_sweeps: int):
    smoother_dtype = jnp.float32
    coeffs_smooth = coeffs_dense.astype(smoother_dtype)
    rhs_smooth = rhs_dense.astype(smoother_dtype)
    safe_diag = jnp.where(jnp.abs(diag_dense) > 1.0e-300, diag_dense, 1.0).astype(smoother_dtype)
    omega = jnp.asarray(2.0 / 3.0, dtype=smoother_dtype)

    def sweep(values, _):
        residual = rhs_smooth - _dense_level_matvec(
            coeffs_smooth,
            values.astype(smoother_dtype),
            level,
        )
        correction = omega * residual / safe_diag
        return values + correction.astype(values.dtype), None

    return jax.lax.scan(sweep, x_dense, None, length=int(n_sweeps))[0]


def _dense_restrict_to_coarse(fine_dense, fine_level, coarse_level):
    transfer = fine_level["structured_transfer"]
    fine_structured = fine_level["structured"]
    coarse_structured = coarse_level["structured"]
    n_ci = int(coarse_structured["shape_i"])
    n_cj = int(coarse_structured["shape_j"])
    target_i = 2 * n_ci
    target_j = 2 * n_cj
    active_fine = (fine_structured["point_index0"] >= 0).astype(fine_dense.dtype)
    masked = fine_dense * active_fine[None, :, :]
    pad_i = max(0, target_i - int(fine_structured["shape_i"]))
    pad_j = max(0, target_j - int(fine_structured["shape_j"]))
    padded = jnp.pad(masked, ((0, 0), (0, pad_i), (0, pad_j)))[:, :target_i, :target_j]
    total = padded.reshape((fine_dense.shape[0], n_ci, 2, n_cj, 2)).sum(axis=(2, 4))
    child_count = transfer["coarse_child_count"].astype(fine_dense.dtype)
    return total / jnp.maximum(child_count[None, :, :], jnp.asarray(1.0, dtype=fine_dense.dtype))


def _dense_prolongate_to_fine(coarse_dense, fine_level):
    fine_structured = fine_level["structured"]
    expanded = jnp.repeat(jnp.repeat(coarse_dense, 2, axis=1), 2, axis=2)
    cropped = expanded[:, : int(fine_structured["shape_i"]), : int(fine_structured["shape_j"])]
    active = fine_structured["point_index0"] >= 0
    return jnp.where(active[None, :, :], cropped, jnp.zeros_like(cropped))


def _dense_project_boundary_correction(values, level):
    structured = level["structured"]
    local_i = structured["local_i"]
    local_j = structured["local_j"]
    boundary0 = level["boundary0"]
    if int(level.get("n_boundary", 0)) == 0:
        return values
    bi = local_i[boundary0]
    bj = local_j[boundary0]
    upstream0 = level["boundary_upstream0"]
    upstream1 = level["boundary_upstream1"]
    ui0 = local_i[upstream0]
    uj0 = local_j[upstream0]
    ui1 = local_i[upstream1]
    uj1 = local_j[upstream1]
    upstream_value = jnp.where(
        level["boundary_has_upstream1"][None, :],
        0.5 * (values[:, ui0, uj0] + values[:, ui1, uj1]),
        values[:, ui0, uj0],
    )
    projected = jnp.where(level["boundary_types"][None, :] == 2, upstream_value, jnp.zeros_like(upstream_value))
    return values.at[:, bi, bj].set(projected, unique_indices=True)


def _dense_to_flat(values):
    return values.reshape((values.shape[0], -1))


def _flat_to_dense(values, shape):
    return values.reshape((values.shape[0], int(shape[0]), int(shape[1])))


def structured_field_matvec_batched(coeffs, x, static, level_index: int, *, level_operators=None):
    """Apply one hierarchy-level matrix-free operator through dense Cartesian tiles."""

    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index)]
    if "structured" not in level:
        if level_operators is not None:
            coeffs = level_operators[int(level_index)]["coeffs"]
        if int(level_index) == 0:
            return _field_matvec_matrix_free_batched(coeffs, x, static)
        return _level_field_matvec_matrix_free_batched(coeffs, x, static, int(level_index))
    if level_operators is not None:
        coeffs = level_operators[int(level_index)]["coeffs"]
    return _structured_level_matvec_batched(coeffs, x, level)


def structured_field_operator_residual_batched(coeffs, x, rhs, static, *, level_operators=None):
    """Return ``A @ x - rhs`` using the structured finest-level matvec."""

    matvec = structured_field_matvec_batched(
        coeffs,
        x,
        static,
        0,
        level_operators=level_operators,
    )
    structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    if rhs.ndim >= 3 and rhs.shape[-2:] == (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
    ):
        matvec = _compressed_to_dense_batched(matvec, structured)
    return matvec - rhs


def _structured_level_matvec_batched(level_coeffs, x, level):
    structured = level["structured"]
    if level_coeffs.ndim >= 4 and level_coeffs.shape[-3:] == (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
        5,
    ):
        dense = _compressed_to_dense_batched(x, structured)
        return _dense_to_compressed_batched(
            _dense_level_matvec(level_coeffs, dense, level),
            structured,
        )
    dense = _compressed_to_dense_batched(x, structured)
    inner_i = structured["inner_i"]
    inner_j = structured["inner_j"]
    stencil_values = jnp.stack(
        [
            dense[:, inner_i - 1, inner_j],
            dense[:, inner_i + 1, inner_j],
            dense[:, inner_i, inner_j - 1],
            dense[:, inner_i, inner_j + 1],
            dense[:, inner_i, inner_j],
        ],
        axis=2,
    )
    inner_values = jnp.sum(level_coeffs.astype(x.dtype) * stencil_values, axis=2)
    out = jnp.zeros_like(x)
    out = out.at[:, level["inner0"]].set(inner_values, unique_indices=True)
    out = out.at[:, level["boundary0"]].set(x[:, level["boundary0"]], unique_indices=True)
    return out.at[:, level["ghost0"]].set(x[:, level["ghost0"]], unique_indices=True)


def _compressed_to_dense_batched(values, structured):
    return jnp.zeros(
        (
            values.shape[0],
            int(structured["shape_i"]),
            int(structured["shape_j"]),
        ),
        dtype=values.dtype,
    ).at[:, structured["local_i"], structured["local_j"]].set(values, unique_indices=True)


def _dense_to_compressed_batched(values, structured):
    return values[:, structured["local_i"], structured["local_j"]]


def _field_guess_to_dense_batched(values, structured):
    if values.ndim == 3:
        return values
    return _compressed_to_dense_batched(values, structured)


def compressed_fields_to_structured_tiles(values, static):
    """Convert toroidal compressed fields ``(..., n_mesh)`` to structured RZ tiles."""

    structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    if values.ndim >= 2 and values.shape[-2:] == (int(structured["shape_i"]), int(structured["shape_j"])):
        return values
    leading = values.shape[:-1]
    flat = values.reshape((-1, values.shape[-1]))
    tiled = _compressed_to_dense_batched(flat, structured)
    return tiled.reshape(tuple(leading) + tiled.shape[1:])


def structured_tiles_to_compressed_fields(values, static):
    """Convert structured RZ tile fields ``(..., n_i, n_j)`` to compressed point fields."""

    structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    if values.ndim >= 1 and values.shape[-1] == int(structured["local_i"].shape[0]):
        return values
    leading = values.shape[:-2]
    flat = values.reshape((-1,) + values.shape[-2:])
    compressed = _dense_to_compressed_batched(flat, structured)
    return compressed.reshape(tuple(leading) + compressed.shape[1:])


def compressed_distribution_to_structured_tiles(values, static):
    """Convert distribution values ``(..., n_mesh, n_vp, n_mu)`` to structured RZ tiles."""

    structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    tile_shape = (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
    )
    if values.ndim >= 4 and values.shape[-4:-2] == tile_shape:
        return values
    leading = values.shape[:-3]
    n_vp = int(values.shape[-2])
    n_mu = int(values.shape[-1])
    flat = values.reshape((-1, values.shape[-3], n_vp, n_mu))
    tiled = jnp.zeros(
        (
            flat.shape[0],
            tile_shape[0],
            tile_shape[1],
            n_vp,
            n_mu,
        ),
        dtype=values.dtype,
    ).at[:, structured["local_i"], structured["local_j"], :, :].set(flat, unique_indices=True)
    return tiled.reshape(tuple(leading) + tiled.shape[1:])


def structured_distribution_to_compressed(values, static):
    """Convert distribution values ``(..., n_i, n_j, n_vp, n_mu)`` to compressed mesh layout."""

    structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    n_mesh = int(structured["local_i"].shape[0])
    if values.ndim >= 3 and values.shape[-3] == n_mesh:
        return values
    leading = values.shape[:-4]
    flat = values.reshape((-1,) + values.shape[-4:])
    compressed = flat[:, structured["local_i"], structured["local_j"], :, :]
    return compressed.reshape(tuple(leading) + compressed.shape[1:])


def is_structured_distribution_tiles(values, static) -> bool:
    structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    return values.ndim >= 4 and values.shape[-4:-2] == (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
    )


def is_structured_field_tiles(values, static) -> bool:
    structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    return values.ndim >= 2 and values.shape[-2:] == (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
    )


def _require_structured_hierarchy(static) -> None:
    levels = static.field_solver_arrays.get("gmg_hierarchy", ())
    missing = [index for index, level in enumerate(levels) if "structured" not in level]
    if missing:
        raise ValueError(f"jax_gmg_structured requires structured GMG level metadata; missing levels {missing}")
