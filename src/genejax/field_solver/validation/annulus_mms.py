"""Annulus weighted-Poisson manufactured-solution validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from genejax.field_solver.hierarchy import (
    attach_inner_restriction,
    coarsen_cut_cell_geometry,
    jaxify_hierarchy,
    make_host_level,
    make_static_from_levels,
)
from genejax.field_solver.operators import (
    build_operator_hierarchy_from_components,
    field_matvec_batched,
)
from genejax.field_solver.stage import solve_field_operator


@dataclass(frozen=True)
class AnnulusMMSConfig:
    """Configuration for the annulus weighted-Poisson MMS case."""

    n: int = 64
    levels: int = 1
    batch_size: int = 2
    inner_radius: float = 0.22
    outer_radius: float = 0.45
    alpha: float = 0.0
    weight_amplitude: float = 0.5
    rtol: float = 1.0e-10
    atol: float = 1.0e-14
    maxiter: int = 100


def run_annulus_mms(config: AnnulusMMSConfig) -> dict[str, Any]:
    """Run the HYPRE field solver on a self-contained MMS problem."""

    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    host_levels = build_annulus_hierarchy(config)
    levels = jaxify_hierarchy(tuple(host_levels), jnp)
    static = make_static_from_levels(levels, jnp)
    operators = build_jax_operators(host_levels, static, config, jnp)

    base_exact = jnp.asarray(manufactured_exact(host_levels[0], config), dtype=jnp.float64)
    exact_rows = [
        jnp.asarray(1.0 + 0.125 * batch_index, dtype=jnp.float64) * base_exact
        for batch_index in range(config.batch_size)
    ]
    x_exact = jnp.stack(exact_rows, axis=0)
    coeffs = jnp.broadcast_to(operators[0]["coeffs"], (config.batch_size,) + operators[0]["coeffs"].shape)
    rhs = field_matvec_batched(coeffs, x_exact, static)
    x0 = jnp.zeros_like(x_exact).at[:, levels[0]["boundary0"]].set(
        x_exact[:, levels[0]["boundary0"]],
        unique_indices=True,
    )
    h0 = host_levels[0]
    co0 = jnp.asarray(coefficient_values(h0, config), dtype=jnp.float64)
    co_batched = jnp.broadcast_to(co0[None, :], (config.batch_size, int(h0["n_points"])))
    xi0 = jnp.ones((len(h0["inner0"]),), dtype=jnp.float64)
    lam_batched = jnp.full((config.batch_size, len(h0["inner0"])), float(config.alpha), dtype=jnp.float64)

    solution, info = solve_field_operator(
        co_batched,
        xi0,
        lam_batched,
        rhs,
        static,
        x0=x0,
        tol=config.rtol,
        atol=config.atol,
        maxiter=config.maxiter,
    )
    residual = field_matvec_batched(coeffs, solution, static) - rhs
    inner0 = static.field_solver_arrays["inner0"]
    solution_error = solution[:, inner0] - x_exact[:, inner0]
    solution_relative_error = jnp.linalg.norm(solution_error.ravel()) / jnp.linalg.norm(x_exact[:, inner0].ravel())
    residual_relative_norm = jnp.linalg.norm(residual[:, inner0].ravel()) / jnp.linalg.norm(rhs[:, inner0].ravel())
    jax.block_until_ready((solution_relative_error, residual_relative_norm, info["iterations"]))
    devices = jax.devices()
    return {
        "schema": "genejax.field_solver.annulus_mms.v1",
        "jax_backend": jax.default_backend(),
        "device": str(devices[0]) if devices else "none",
        "grid_points": int(config.n),
        "mesh_levels": int(config.levels),
        "batch_size": int(config.batch_size),
        "policy": {
            "solver": "hypre",
            "krylov": "pcg",
            "preconditioner": "boomeramg",
            "rtol": float(config.rtol),
            "atol": float(config.atol),
            "maxiter": int(config.maxiter),
        },
        "level_active_points": [int(level["n_points"]) for level in host_levels],
        "level_inner_points": [int(level["inner0"].shape[0]) for level in host_levels],
        "iterations": int(np.asarray(info["iterations"])),
        "maxiter": int(config.maxiter),
        "solution_relative_error": float(np.asarray(solution_relative_error)),
        "solution_relative_error_tol": 1.0e-6,
        "residual_relative_norm": float(np.asarray(residual_relative_norm)),
        "residual_relative_norm_tol": 5.0 * float(config.rtol),
        "ok": bool(
            float(np.asarray(solution_relative_error)) <= 1.0e-6
            and float(np.asarray(residual_relative_norm)) <= 5.0 * float(config.rtol)
            and int(np.asarray(info["iterations"])) <= int(config.maxiter)
        ),
    }


def build_annulus_hierarchy(config: AnnulusMMSConfig) -> list[dict[str, Any]]:
    """Build compressed cut-cell annulus mesh levels."""

    n = int(config.n)
    h0 = 1.0 / float(n + 1)
    cart_i, cart_j, pinfo = finest_annulus_points(
        n=n,
        inner_radius=config.inner_radius,
        outer_radius=config.outer_radius,
    )
    levels: list[dict[str, Any]] = []
    for level_index in range(int(config.levels)):
        pinfo = complete_inner_stencils(cart_i, cart_j, pinfo)
        levels.append(make_host_level(cart_i, cart_j, pinfo, spacing=h0 * float(2**level_index), level_index=level_index))
        if level_index == int(config.levels) - 1:
            break
        transfer = coarsen_cut_cell_geometry(cart_i, cart_j, pinfo)
        fine = levels[-1]
        cart_i = transfer["coarse_cart_i"]
        cart_j = transfer["coarse_cart_j"]
        pinfo = complete_inner_stencils(cart_i, cart_j, transfer["coarse_pinfo"])
        fine_to_coarse = transfer["fine_to_coarse"]
        fine["fine_to_coarse"] = fine_to_coarse
        counts = np.bincount(fine_to_coarse, minlength=int(cart_i.size)).astype(np.float64)
        fine["restriction_weights"] = (1.0 / counts[fine_to_coarse]).astype(np.float64)
        fine["coarse_n_points"] = int(cart_i.size)
        attach_inner_restriction(fine, pinfo, fine_to_coarse)
    return levels


def finest_annulus_points(*, n: int, inner_radius: float, outer_radius: float):
    h = 1.0 / float(n + 1)
    grid_i, grid_j = np.meshgrid(
        np.arange(1, n + 2, dtype=np.int32),
        np.arange(1, n + 2, dtype=np.int32),
        indexing="ij",
    )
    x = grid_i.astype(np.float64) * h
    y = grid_j.astype(np.float64) * h
    r = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
    active = (r >= float(inner_radius)) & (r <= float(outer_radius))
    active &= (grid_i > 1) & (grid_i < n + 1) & (grid_j > 1) & (grid_j < n + 1)
    cart_i = grid_i[active].astype(np.int32)
    cart_j = grid_j[active].astype(np.int32)
    active_set = {(int(i), int(j)) for i, j in zip(cart_i, cart_j, strict=True)}
    pinfo = np.empty((cart_i.size,), dtype=np.int32)
    for index, (i, j) in enumerate(zip(cart_i, cart_j, strict=True)):
        neighbors = ((int(i) - 1, int(j)), (int(i) + 1, int(j)), (int(i), int(j) - 1), (int(i), int(j) + 1))
        pinfo[index] = 1 if all(neighbor in active_set for neighbor in neighbors) else 2
    return cart_i, cart_j, pinfo


def complete_inner_stencils(cart_i: np.ndarray, cart_j: np.ndarray, pinfo: np.ndarray) -> np.ndarray:
    out = np.asarray(pinfo, dtype=np.int32).copy()
    active_set = {(int(i), int(j)) for i, j in zip(cart_i, cart_j, strict=True)}
    changed = True
    while changed:
        changed = False
        for index, (i, j) in enumerate(zip(cart_i, cart_j, strict=True)):
            if int(out[index]) != 1:
                continue
            neighbors = ((int(i) - 1, int(j)), (int(i) + 1, int(j)), (int(i), int(j) - 1), (int(i), int(j) + 1))
            if not all(neighbor in active_set for neighbor in neighbors):
                out[index] = 2
                changed = True
    return out


def build_jax_operators(host_levels, static, config: AnnulusMMSConfig, jnp):
    co_levels = tuple(jnp.asarray(coefficient_values(level, config), dtype=jnp.float64) for level in host_levels)
    xi_levels = tuple(
        jnp.ones((int(level["inner0"].shape[0]),), dtype=jnp.float64)
        for level in static.field_solver_arrays["levels"]
    )
    lambda_levels = tuple(
        jnp.full((int(level["inner0"].shape[0]),), float(config.alpha), dtype=jnp.float64)
        for level in static.field_solver_arrays["levels"]
    )
    return build_operator_hierarchy_from_components(co_levels, xi_levels, lambda_levels, static)


def coefficient_values(level: dict[str, Any], config: AnnulusMMSConfig) -> np.ndarray:
    cart_i = np.asarray(level["cart_i"], dtype=np.float64)
    cart_j = np.asarray(level["cart_j"], dtype=np.float64)
    h = float(level["spacing"])
    x = cart_i * h
    y = cart_j * h
    return 1.0 + float(config.weight_amplitude) * np.sin(2.0 * np.pi * x) * np.sin(2.0 * np.pi * y)


def manufactured_exact(level: dict[str, Any], config: AnnulusMMSConfig) -> np.ndarray:
    cart_i = np.asarray(level["cart_i"], dtype=np.float64)
    cart_j = np.asarray(level["cart_j"], dtype=np.float64)
    h = float(level["spacing"])
    x = cart_i * h
    y = cart_j * h
    r = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2)
    theta = np.arctan2(y - 0.5, x - 0.5)
    radial = (r - float(config.inner_radius)) / (float(config.outer_radius) - float(config.inner_radius))
    values = np.sin(np.pi * radial) * (1.0 + 0.25 * np.cos(2.0 * theta))
    return values.astype(np.float64)
