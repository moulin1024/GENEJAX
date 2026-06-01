"""Structured-grid JAX GMG field solves.

This module keeps the public compressed-vector interface used by the current
runtime, but applies hierarchy matvec/transfer operations through dense
Cartesian sidecar metadata when available.  It is intentionally a separate
backend from ``jax_gmg`` so the legacy compressed/CSR path remains unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh
from jax.sharding import PartitionSpec as P

from .jax import (
    _DEFAULT_GMG_COARSEST_SWEEPS,
    _DEFAULT_GMG_POSTSWEEPS,
    _DEFAULT_GMG_PRESWEEPS,
    _batched_norm,
    _bicgstab_batched_while_loop,
    _field_matvec_matrix_free_batched,
    _level_field_matvec_matrix_free_batched,
    _operator_hierarchy_as_dtype,
    _safe_divide,
)


@dataclass(frozen=True)
class StructuredFieldJShardingConfig:
    """One-dimensional structured field decomposition along tile ``j``."""

    n_procs_j: int
    axis_name: str = "rz_j"
    use_shard_map: bool | str = "auto"

    def __post_init__(self) -> None:
        if int(self.n_procs_j) < 1:
            raise ValueError("n_procs_j must be >= 1")
        if not str(self.axis_name):
            raise ValueError("axis_name must be non-empty")
        if self.use_shard_map not in {True, False, "auto"}:
            raise ValueError("use_shard_map must be True, False, or 'auto'")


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


def solve_field_operator_gmg_structured_jsharded_batched(
    coeffs,
    rhs,
    diag,
    static,
    config: StructuredFieldJShardingConfig,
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
    """Solve tile-resident field systems with a 1D ``j`` decomposition."""

    validate_structured_j_sharding(static, config)
    if preconditioner_precision not in {"fp64", "fp32"}:
        raise ValueError(
            f"preconditioner_precision={preconditioner_precision!r} is not supported; use 'fp64' or 'fp32'."
        )
    if level_operators is None:
        raise ValueError("structured j-sharded GMG requires tile-resident level_operators")
    dense_levels = _require_dense_level_operators(level_operators, static)
    finest_structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    _require_dense_coeff_batch(coeffs, finest_structured, name="coeffs")
    rhs = _require_dense_field_batch(rhs, finest_structured, name="rhs")
    diag = _require_dense_field_batch(diag, finest_structured, name="diag")
    x0 = None if x0 is None else _require_dense_field_batch(x0, finest_structured, name="x0")
    local_levels = _jsharded_split_levels(dense_levels, static, config)
    local_rhs = _split_j_axis(rhs, int(config.n_procs_j), axis=-1)
    local_diag = _split_j_axis(diag, int(config.n_procs_j), axis=-1)
    local_x0 = None if x0 is None else _split_j_axis(x0, int(config.n_procs_j), axis=-1)
    precond_levels = local_levels
    precond_diag = local_diag
    if preconditioner_precision == "fp32":
        precond_levels = _jsharded_split_levels(
            _require_dense_level_operators(_operator_hierarchy_as_dtype(level_operators, jnp.float32), static),
            static,
            config,
        )
        precond_diag = local_diag.astype(jnp.float32)

    def body(levels_local, rhs_local, diag_local, precond_levels_local, precond_diag_local, x0_local):
        return _solve_jsharded_local_batched(
            levels_local,
            rhs_local,
            diag_local,
            config,
            precond_levels_local=precond_levels_local,
            precond_diag_local=precond_diag_local,
            x0_local=x0_local,
            tol=tol,
            atol=atol,
            maxiter=maxiter,
            preconditioner_precision=preconditioner_precision,
            gmg_presweeps=gmg_presweeps,
            gmg_postsweeps=gmg_postsweeps,
            gmg_coarsest_sweeps=gmg_coarsest_sweeps,
        )

    local_solution, residual_norm, relative_residual, iterations = _run_jsharded_body(
        body,
        (
            local_levels,
            local_rhs,
            local_diag,
            precond_levels,
            precond_diag,
            jnp.zeros_like(local_rhs) if local_x0 is None else local_x0,
        ),
        config,
        out_specs=_jsharded_solver_out_specs(str(config.axis_name)),
    )
    solution = _merge_j_axis(local_solution)
    return solution, {
        "max_residual_norm": jnp.max(residual_norm),
        "max_relative_residual": jnp.max(relative_residual),
        "iterations": jnp.max(iterations),
    }


def structured_field_jsharded_matvec_batched(coeffs, x, static, config: StructuredFieldJShardingConfig, *, level_index: int = 0):
    """Apply a structured level matvec through the same j-sharded halo path."""

    validate_structured_j_sharding(static, config)
    level = static.field_solver_arrays["gmg_hierarchy"][int(level_index)]
    structured = level["structured"]
    _require_dense_coeff_batch(coeffs, structured, name="coeffs")
    _require_dense_field_batch(x, structured, name="x")
    dense_levels = (
        {
            "level": level,
            "coeffs": coeffs,
            "diag": jnp.ones(x.shape, dtype=x.dtype),
        },
    )
    local_levels = _jsharded_split_levels(dense_levels, static, config)
    local_x = _split_j_axis(x, int(config.n_procs_j), axis=-1)

    def body(levels_local, x_local):
        return _jsharded_level_matvec(levels_local[0], x_local, config)

    local_out = _run_jsharded_body(
        lambda levels, values: body(levels, values),
        (local_levels, local_x),
        config,
        out_specs=P(str(config.axis_name)),
    )
    return _merge_j_axis(local_out)


def structured_field_jsharded_vcycle_batched(
    rhs,
    diag,
    static,
    config: StructuredFieldJShardingConfig,
    *,
    level_operators,
    preconditioner_precision: str = "fp32",
    gmg_presweeps: int | None = None,
    gmg_postsweeps: int | None = None,
    gmg_coarsest_sweeps: int | None = None,
):
    """Apply one distributed structured GMG V-cycle to tile-resident RHS."""

    validate_structured_j_sharding(static, config)
    dense_levels = _require_dense_level_operators(level_operators, static)
    finest_structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    rhs = _require_dense_field_batch(rhs, finest_structured, name="rhs")
    diag = _require_dense_field_batch(diag, finest_structured, name="diag")
    if preconditioner_precision == "fp32":
        rhs_in = rhs.astype(jnp.float32)
        diag_in = diag.astype(jnp.float32)
        dense_levels = _require_dense_level_operators(_operator_hierarchy_as_dtype(level_operators, jnp.float32), static)
    elif preconditioner_precision == "fp64":
        rhs_in = rhs
        diag_in = diag
    else:
        raise ValueError(
            f"preconditioner_precision={preconditioner_precision!r} is not supported; use 'fp64' or 'fp32'."
        )
    local_levels = _jsharded_split_levels(dense_levels, static, config)
    local_rhs = _split_j_axis(rhs_in, int(config.n_procs_j), axis=-1)
    local_diag = _split_j_axis(diag_in, int(config.n_procs_j), axis=-1)

    def body(levels_local, rhs_local, diag_local):
        out = _jsharded_gmg_vcycle_preconditioner(
            rhs_local,
            diag_local,
            levels_local,
            config,
            presweeps_override=gmg_presweeps,
            postsweeps_override=gmg_postsweeps,
            coarsest_sweeps_override=gmg_coarsest_sweeps,
        )
        return out.astype(rhs.dtype)

    local_out = _run_jsharded_body(
        body,
        (local_levels, local_rhs, local_diag),
        config,
        out_specs=P(str(config.axis_name)),
    )
    return _merge_j_axis(local_out)


def validate_structured_j_sharding(static, config: StructuredFieldJShardingConfig) -> None:
    """Validate v1 j-only decomposition constraints for every GMG level."""

    _require_structured_hierarchy(static)
    n_procs_j = int(config.n_procs_j)
    levels = static.field_solver_arrays["gmg_hierarchy"]
    for level_index, level in enumerate(levels):
        shape_j = int(level["structured"]["shape_j"])
        if shape_j % n_procs_j != 0:
            raise ValueError(
                f"structured j sharding requires level {level_index} shape_j={shape_j} "
                f"to be divisible by n_procs_j={n_procs_j}"
            )
    for level_index in range(len(levels) - 1):
        fine_j = int(levels[level_index]["structured"]["shape_j"]) // n_procs_j
        coarse_j = int(levels[level_index + 1]["structured"]["shape_j"]) // n_procs_j
        if fine_j != 2 * coarse_j:
            raise ValueError(
                "structured j sharding requires local j blocks to align with 2x coarsening; "
                f"level {level_index} local_j={fine_j}, coarse local_j={coarse_j}"
            )


def _solve_jsharded_local_batched(
    levels_local,
    rhs_local,
    diag_local,
    config: StructuredFieldJShardingConfig,
    *,
    precond_levels_local,
    precond_diag_local,
    x0_local,
    tol: float,
    atol: float,
    maxiter: int,
    preconditioner_precision: str,
    gmg_presweeps: int | None,
    gmg_postsweeps: int | None,
    gmg_coarsest_sweeps: int | None,
):
    def matvec(x):
        return _jsharded_level_matvec(levels_local[0], x, config)

    def precondition(x):
        if preconditioner_precision == "fp32":
            out = _jsharded_gmg_vcycle_preconditioner(
                x.astype(jnp.float32),
                precond_diag_local,
                precond_levels_local,
                config,
                presweeps_override=gmg_presweeps,
                postsweeps_override=gmg_postsweeps,
                coarsest_sweeps_override=gmg_coarsest_sweeps,
            )
            return out.astype(x.dtype)
        return _jsharded_gmg_vcycle_preconditioner(
            x,
            precond_diag_local,
            precond_levels_local,
            config,
            presweeps_override=gmg_presweeps,
            postsweeps_override=gmg_postsweeps,
            coarsest_sweeps_override=gmg_coarsest_sweeps,
        )

    solution, iterations = _jsharded_bicgstab_batched_while_loop(
        matvec,
        rhs_local,
        x0=x0_local,
        tol=tol,
        atol=atol,
        maxiter=maxiter,
        M=precondition,
        axis_name=str(config.axis_name),
    )
    residual = matvec(solution) - rhs_local
    residual_norm = _jsharded_batched_norm(residual, str(config.axis_name))
    rhs_norm = _jsharded_batched_norm(rhs_local, str(config.axis_name))
    relative_residual = residual_norm / jnp.maximum(rhs_norm, jnp.asarray(1.0e-300, dtype=jnp.float64))
    return solution, jnp.max(residual_norm), jnp.max(relative_residual), jnp.max(iterations)


def _jsharded_bicgstab_batched_while_loop(matvec, rhs, *, x0, tol: float, atol: float, maxiter: int, M, axis_name: str):
    x = x0
    r = rhs - matvec(x)
    r_hat = r
    zeros = jnp.zeros_like(rhs)
    rho = jnp.ones((rhs.shape[0],), dtype=rhs.dtype)
    alpha = jnp.ones((rhs.shape[0],), dtype=rhs.dtype)
    omega = jnp.ones((rhs.shape[0],), dtype=rhs.dtype)
    v = zeros
    p = zeros
    rhs_norm = _jsharded_batched_norm(rhs, axis_name)
    threshold = jnp.maximum(
        jnp.asarray(float(atol), dtype=rhs.dtype),
        jnp.asarray(float(tol), dtype=rhs.dtype) * rhs_norm,
    )
    residual_norm = _jsharded_batched_norm(r, axis_name)
    eps = jnp.asarray(1.0e-300, dtype=rhs.dtype)
    counts = jnp.zeros((rhs.shape[0],), dtype=jnp.int32)

    def active_mask(residual_norm, omega):
        return (residual_norm > threshold) & (jnp.abs(omega) > eps)

    def keep_going(carry):
        iteration, _x, _r, _r_hat, _rho, _alpha, omega, _v, _p, residual_norm, _counts = carry
        return (iteration < int(maxiter)) & jnp.any(active_mask(residual_norm, omega))

    def choose(mask, new, old):
        return jnp.where(mask[:, None, None], new, old)

    def choose_scalar(mask, new, old):
        return jnp.where(mask, new, old)

    def body(carry):
        iteration, x, r, r_hat, rho_old, alpha_old, omega_old, v_old, p_old, residual_norm_old, counts = carry
        active = active_mask(residual_norm_old, omega_old)
        rho_new = _jsharded_batched_vdot(r_hat, r, axis_name)
        beta = _safe_divide(rho_new, rho_old, eps) * _safe_divide(alpha_old, omega_old, eps)
        p = r + beta[:, None, None] * (p_old - omega_old[:, None, None] * v_old)
        p_hat = M(p)
        v = matvec(p_hat)
        alpha_new = _safe_divide(rho_new, _jsharded_batched_vdot(r_hat, v, axis_name), eps)
        s = r - alpha_new[:, None, None] * v
        s_hat = M(s)
        t = matvec(s_hat)
        omega_new = _safe_divide(
            _jsharded_batched_vdot(t, s, axis_name),
            _jsharded_batched_vdot(t, t, axis_name),
            eps,
        )
        x_next = x + alpha_new[:, None, None] * p_hat + omega_new[:, None, None] * s_hat
        r_next = s - omega_new[:, None, None] * t
        residual_norm = _jsharded_batched_norm(r_next, axis_name)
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


def _jsharded_gmg_vcycle_preconditioner(
    rhs,
    diag,
    levels_local,
    config: StructuredFieldJShardingConfig,
    *,
    presweeps_override: int | None = None,
    postsweeps_override: int | None = None,
    coarsest_sweeps_override: int | None = None,
):
    n_levels = len(levels_local)
    presweeps = _DEFAULT_GMG_PRESWEEPS if presweeps_override is None else int(presweeps_override)
    postsweeps = _DEFAULT_GMG_POSTSWEEPS if postsweeps_override is None else int(postsweeps_override)

    def level_diag(diag_values, level_index: int):
        if int(level_index) == 0:
            return diag_values
        return levels_local[int(level_index)]["diag"].astype(diag_values.dtype)

    def vcycle(level_index: int, rhs_values, diag_values):
        x = jnp.zeros_like(rhs_values)
        if int(level_index) == n_levels - 1:
            return _jsharded_weighted_jacobi_smoother(
                levels_local[int(level_index)],
                rhs_values,
                diag_values,
                x,
                config,
                n_sweeps=_DEFAULT_GMG_COARSEST_SWEEPS
                if coarsest_sweeps_override is None
                else int(coarsest_sweeps_override),
            )
        x = _jsharded_weighted_jacobi_smoother(
            levels_local[int(level_index)],
            rhs_values,
            diag_values,
            x,
            config,
            n_sweeps=presweeps,
        )
        residual = rhs_values - _jsharded_level_matvec(levels_local[int(level_index)], x, config)
        coarse_rhs = _jsharded_restrict_to_coarse(residual, levels_local[int(level_index)], levels_local[int(level_index) + 1])
        coarse_diag = level_diag(diag_values, int(level_index) + 1)
        coarse_correction = vcycle(int(level_index) + 1, coarse_rhs, coarse_diag)
        fine_correction = _jsharded_project_boundary_correction(
            _jsharded_prolongate_to_fine(coarse_correction, levels_local[int(level_index)]),
            levels_local[int(level_index)],
            config,
        )
        x = x + fine_correction
        return _jsharded_weighted_jacobi_smoother(
            levels_local[int(level_index)],
            rhs_values,
            diag_values,
            x,
            config,
            n_sweeps=postsweeps,
        )

    return vcycle(0, rhs, diag)


def _jsharded_weighted_jacobi_smoother(level_local, rhs_local, diag_local, x_local, config, *, n_sweeps: int):
    smoother_dtype = jnp.float32
    rhs_smooth = rhs_local.astype(smoother_dtype)
    safe_diag = jnp.where(jnp.abs(diag_local) > 1.0e-300, diag_local, 1.0).astype(smoother_dtype)
    omega = jnp.asarray(2.0 / 3.0, dtype=smoother_dtype)

    def sweep(values, _):
        residual = rhs_smooth - _jsharded_level_matvec(level_local, values.astype(smoother_dtype), config)
        correction = omega * residual / safe_diag
        return values + correction.astype(values.dtype), None

    return jax.lax.scan(sweep, x_local, None, length=int(n_sweeps))[0]


def _jsharded_level_matvec(level_local, x_local, config: StructuredFieldJShardingConfig):
    x_halo = _j_halo_exchange(x_local, config)
    left_i = jnp.pad(x_local, ((0, 0), (1, 0), (0, 0)))[:, :-1, :]
    right_i = jnp.pad(x_local, ((0, 0), (0, 1), (0, 0)))[:, 1:, :]
    down_j = x_halo[:, :, :-2]
    up_j = x_halo[:, :, 2:]
    coeffs = level_local["coeffs"].astype(x_local.dtype)
    out = (
        coeffs[..., 0] * left_i
        + coeffs[..., 1] * right_i
        + coeffs[..., 2] * down_j
        + coeffs[..., 3] * up_j
        + coeffs[..., 4] * x_local
    )
    out = jnp.where(level_local["active_mask"][None, :, :], out, jnp.zeros_like(out))
    return jnp.where(level_local["identity_mask"][None, :, :], x_local, out)


def _j_halo_exchange(x_local, config: StructuredFieldJShardingConfig):
    n_procs_j = int(config.n_procs_j)
    if n_procs_j == 1:
        zeros = jnp.zeros_like(x_local[:, :, :1])
        return jnp.concatenate([zeros, x_local, zeros], axis=2)
    axis_name = str(config.axis_name)
    rank = jax.lax.axis_index(axis_name)
    left_pairs = [(idx, (idx + 1) % n_procs_j) for idx in range(n_procs_j)]
    right_pairs = [(idx, (idx - 1) % n_procs_j) for idx in range(n_procs_j)]
    left_halo = jax.lax.ppermute(x_local[:, :, -1:], axis_name=axis_name, perm=left_pairs)
    right_halo = jax.lax.ppermute(x_local[:, :, :1], axis_name=axis_name, perm=right_pairs)
    left_halo = jnp.where(rank == 0, jnp.zeros_like(left_halo), left_halo)
    right_halo = jnp.where(rank == n_procs_j - 1, jnp.zeros_like(right_halo), right_halo)
    return jnp.concatenate([left_halo, x_local, right_halo], axis=2)


def _jsharded_restrict_to_coarse(fine_local, fine_level_local, coarse_level_local):
    n_ci = int(coarse_level_local["active_mask"].shape[0])
    n_cj = int(coarse_level_local["active_mask"].shape[1])
    active = fine_level_local["active_mask"].astype(fine_local.dtype)
    target_i = 2 * n_ci
    target_j = 2 * n_cj
    masked = fine_local * active[None, :, :]
    pad_i = max(0, target_i - int(fine_local.shape[1]))
    pad_j = max(0, target_j - int(fine_local.shape[2]))
    padded = jnp.pad(masked, ((0, 0), (0, pad_i), (0, pad_j)))[:, :target_i, :target_j]
    total = padded.reshape((fine_local.shape[0], n_ci, 2, n_cj, 2)).sum(axis=(2, 4))
    return total / jnp.maximum(
        fine_level_local["child_count"][None, :, :].astype(fine_local.dtype),
        jnp.asarray(1.0, dtype=fine_local.dtype),
    )


def _jsharded_prolongate_to_fine(coarse_local, fine_level_local):
    expanded = jnp.repeat(jnp.repeat(coarse_local, 2, axis=1), 2, axis=2)
    target_i = int(fine_level_local["active_mask"].shape[0])
    target_j = int(fine_level_local["active_mask"].shape[1])
    cropped = expanded[:, :target_i, :target_j]
    return jnp.where(fine_level_local["active_mask"][None, :, :], cropped, jnp.zeros_like(cropped))


def _jsharded_project_boundary_correction(values, level_local, config: StructuredFieldJShardingConfig):
    value_halo = _j_halo_exchange(values, config)
    local_j = values.shape[2]
    j_base = jnp.arange(local_j, dtype=jnp.int32)[None, :]
    u0_j = jnp.clip(j_base + level_local["upstream0_j_offset"] + 1, 0, local_j + 1)
    u1_j = jnp.clip(j_base + level_local["upstream1_j_offset"] + 1, 0, local_j + 1)
    u0 = value_halo[:, level_local["upstream0_i"], u0_j]
    u1 = value_halo[:, level_local["upstream1_i"], u1_j]
    upstream = jnp.where(level_local["has_upstream1"][None, :, :], 0.5 * (u0 + u1), u0)
    projected = jnp.where(level_local["boundary_type"][None, :, :] == 2, upstream, jnp.zeros_like(upstream))
    return jnp.where(level_local["boundary_mask"][None, :, :], projected, values)


def _jsharded_batched_vdot(a, b, axis_name: str):
    local = jnp.sum(jnp.conj(a) * b, axis=tuple(range(1, a.ndim)))
    return jax.lax.psum(local, axis_name=axis_name)


def _jsharded_batched_norm(values, axis_name: str):
    return jnp.sqrt(jnp.maximum(jnp.real(_jsharded_batched_vdot(values, values, axis_name)), 0.0))


def _jsharded_split_levels(dense_levels, static, config: StructuredFieldJShardingConfig):
    levels = static.field_solver_arrays["gmg_hierarchy"][: len(dense_levels)]
    return tuple(
        {
            "coeffs": _split_j_axis(dense["coeffs"], int(config.n_procs_j), axis=-2),
            "diag": _split_j_axis(dense["diag"], int(config.n_procs_j), axis=-1),
            **_split_jsharded_level_metadata(level, int(config.n_procs_j)),
        }
        for level, dense in zip(levels, dense_levels, strict=True)
    )


def _split_jsharded_level_metadata(level, n_procs_j: int):
    structured = level["structured"]
    pinfo_tile = _level_values_to_dense(level["pinfo"], level).astype(jnp.int32)
    active_mask = structured["point_index0"] >= 0
    inner_mask = pinfo_tile == 1
    identity_mask = active_mask & ~inner_mask
    (
        boundary_mask,
        boundary_type,
        upstream0_i,
        upstream0_j_offset,
        upstream1_i,
        upstream1_j_offset,
        has_upstream1,
    ) = _boundary_projection_tiles(level)
    child_count = jnp.ones((int(structured["shape_i"]), int(structured["shape_j"])), dtype=jnp.float64)
    if "structured_transfer" in level:
        child_count = level["structured_transfer"].get("coarse_child_count", child_count)
    return {
        "active_mask": _split_j_axis(active_mask, n_procs_j, axis=-1),
        "identity_mask": _split_j_axis(identity_mask, n_procs_j, axis=-1),
        "boundary_mask": _split_j_axis(boundary_mask, n_procs_j, axis=-1),
        "boundary_type": _split_j_axis(boundary_type, n_procs_j, axis=-1),
        "upstream0_i": _split_j_axis(upstream0_i, n_procs_j, axis=-1),
        "upstream0_j_offset": _split_j_axis(upstream0_j_offset, n_procs_j, axis=-1),
        "upstream1_i": _split_j_axis(upstream1_i, n_procs_j, axis=-1),
        "upstream1_j_offset": _split_j_axis(upstream1_j_offset, n_procs_j, axis=-1),
        "has_upstream1": _split_j_axis(has_upstream1, n_procs_j, axis=-1),
        "child_count": _split_j_axis(child_count, n_procs_j, axis=-1),
    }


def _boundary_projection_tiles(level):
    structured = level["structured"]
    shape = (int(structured["shape_i"]), int(structured["shape_j"]))
    boundary0 = level["boundary0"]
    bi = structured["local_i"][boundary0]
    bj = structured["local_j"][boundary0]
    upstream0 = level["boundary_upstream0"]
    upstream1 = level["boundary_upstream1"]
    u0_i = structured["local_i"][upstream0]
    u0_j = structured["local_j"][upstream0]
    u1_i = structured["local_i"][upstream1]
    u1_j = structured["local_j"][upstream1]
    boundary_mask = jnp.zeros(shape, dtype=bool).at[bi, bj].set(True, unique_indices=True)
    boundary_type = jnp.zeros(shape, dtype=jnp.int32).at[bi, bj].set(level["boundary_types"], unique_indices=True)
    upstream0_i = jnp.zeros(shape, dtype=jnp.int32).at[bi, bj].set(u0_i, unique_indices=True)
    upstream1_i = jnp.zeros(shape, dtype=jnp.int32).at[bi, bj].set(u1_i, unique_indices=True)
    upstream0_j_offset = jnp.zeros(shape, dtype=jnp.int32).at[bi, bj].set(u0_j - bj, unique_indices=True)
    upstream1_j_offset = jnp.zeros(shape, dtype=jnp.int32).at[bi, bj].set(u1_j - bj, unique_indices=True)
    has_upstream1 = jnp.zeros(shape, dtype=bool).at[bi, bj].set(level["boundary_has_upstream1"], unique_indices=True)
    return boundary_mask, boundary_type, upstream0_i, upstream0_j_offset, upstream1_i, upstream1_j_offset, has_upstream1


def _level_values_to_dense(values, level):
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


def _split_j_axis(values, n_procs_j: int, *, axis: int):
    values = jnp.asarray(values)
    axis = axis % values.ndim
    size = int(values.shape[axis])
    if size % int(n_procs_j) != 0:
        raise ValueError(f"cannot split axis size {size} into {n_procs_j} j shards")
    local = size // int(n_procs_j)
    reshaped = values.reshape(values.shape[:axis] + (int(n_procs_j), local) + values.shape[axis + 1 :])
    return jnp.moveaxis(reshaped, axis, 0)


def _merge_j_axis(values):
    values = jnp.asarray(values)
    n_procs_j = int(values.shape[0])
    local_j = int(values.shape[-1])
    return jnp.moveaxis(values, 0, -2).reshape(values.shape[1:-1] + (n_procs_j * local_j,))


def _run_jsharded_body(body, args, config: StructuredFieldJShardingConfig, *, out_specs):
    n_procs_j = int(config.n_procs_j)
    use_shard_map = config.use_shard_map
    if use_shard_map == "auto":
        use_shard_map = jax.device_count() >= n_procs_j
    if use_shard_map:
        if jax.device_count() < n_procs_j:
            raise ValueError(
                f"requested shard_map with n_procs_j={n_procs_j}, but only {jax.device_count()} JAX devices are available"
            )
        mesh = Mesh(np.asarray(jax.devices()[:n_procs_j]), (str(config.axis_name),))
        in_specs = jax.tree_util.tree_map(lambda _value: P(str(config.axis_name)), args)
        def shard_body(*local_args):
            squeezed_args = jax.tree_util.tree_map(lambda value: jnp.squeeze(value, axis=0), local_args)
            result = body(*squeezed_args)
            return _expand_partitioned_outputs(result, out_specs)

        return jax.shard_map(
            shard_body,
            mesh=mesh,
            in_specs=in_specs,
            out_specs=out_specs,
            check_vma=False,
        )(*args)
    return jax.vmap(body, axis_name=str(config.axis_name))(*args)


def _jsharded_solver_out_specs(axis_name: str):
    return (
        P(axis_name),
        P(),
        P(),
        P(),
    )


def _expand_partitioned_outputs(value, spec):
    if isinstance(spec, tuple) and not isinstance(spec, P):
        return type(value)(
            _expand_partitioned_outputs(item, item_spec)
            for item, item_spec in zip(value, spec, strict=True)
        )
    if _spec_has_sharded_leading_axis(spec):
        return jnp.expand_dims(value, axis=0)
    return value


def _spec_has_sharded_leading_axis(spec) -> bool:
    try:
        items = tuple(spec)
    except TypeError:
        return False
    return bool(items) and items[0] is not None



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
