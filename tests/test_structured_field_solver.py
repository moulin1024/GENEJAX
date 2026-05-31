from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from genejax.numerics.gmg_linear_solves import build_operator_hierarchy_from_components
from genejax.numerics.gmg_linear_solves.jax import _field_matvec_matrix_free_batched
from genejax.numerics.gmg_linear_solves.structured_jax import (
    solve_field_operator_gmg_structured_batched,
    structured_field_matvec_batched,
)
from genejax.workflows.jax_runtime.field_cache import (
    _attach_structured_gmg_metadata,
    _field_equation_stencil_from_cells,
    _jaxify_gmg_hierarchy,
)


def test_structured_field_matvec_matches_compressed_matrix_free() -> None:
    static = _structured_static((5, 3))
    levels = static.field_solver_arrays["gmg_hierarchy"]
    level_operators = _operator_levels(static, batch_size=2)
    x = jnp.arange(2 * int(levels[0]["n_points"]), dtype=jnp.float64).reshape((2, int(levels[0]["n_points"])))

    structured = structured_field_matvec_batched(level_operators[0]["coeffs"], x, static, 0)
    compressed = _field_matvec_matrix_free_batched(level_operators[0]["coeffs"], x, static)

    np.testing.assert_allclose(np.asarray(structured), np.asarray(compressed), rtol=0.0, atol=1.0e-12)


def test_structured_field_solver_backend_solves_small_system() -> None:
    static = _structured_static((9, 5, 3))
    level_operators = _operator_levels(static, batch_size=1)
    coeffs = level_operators[0]["coeffs"]
    diag = level_operators[0]["diag"]
    n_points = int(static.field_solver_arrays["n_points"])
    x_exact = jnp.sin(0.17 * (jnp.arange(n_points, dtype=jnp.float64) + 1.0))[None, :]
    rhs = structured_field_matvec_batched(coeffs, x_exact, static, 0)

    solution, diagnostics = jax.jit(
        lambda: solve_field_operator_gmg_structured_batched(
            coeffs,
            rhs,
            diag,
            static,
            level_operators=level_operators,
            x0=jnp.zeros_like(x_exact),
            tol=1.0e-10,
            atol=1.0e-12,
            maxiter=30,
            preconditioner_precision="fp32",
            gmg_presweeps=3,
            gmg_postsweeps=3,
            gmg_coarsest_sweeps=8,
        )
    )()
    jax.block_until_ready((solution, diagnostics["iterations"]))

    relative_error = jnp.linalg.norm(solution - x_exact) / jnp.linalg.norm(x_exact)
    assert float(np.asarray(relative_error)) < 1.0e-6
    assert int(np.asarray(diagnostics["iterations"])) <= 30


def _structured_static(sizes: tuple[int, ...]):
    host_levels = [_host_level(size, level_index) for level_index, size in enumerate(sizes)]
    for level_index in range(len(host_levels) - 1):
        fine = host_levels[level_index]
        coarse = host_levels[level_index + 1]
        fine_to_coarse = _fine_to_coarse(
            np.asarray(fine["cart_i"]),
            np.asarray(fine["cart_j"]),
            int(coarse["n_points"]),
        )
        counts = np.bincount(fine_to_coarse, minlength=int(coarse["n_points"])).astype(np.float64)
        fine["fine_to_coarse"] = fine_to_coarse.astype(np.int32)
        fine["restriction_weights"] = (1.0 / counts[fine_to_coarse]).astype(np.float64)
        fine["coarse_n_points"] = int(coarse["n_points"])
        _attach_inner_restriction(fine, coarse, fine_to_coarse)
    _attach_structured_gmg_metadata(host_levels)
    levels = _jaxify_gmg_hierarchy(tuple(host_levels), jnp)
    return SimpleNamespace(
        field_solver_arrays={
            "gmg_hierarchy": levels,
            "gmg_n_levels": len(levels),
            "gmg_presweeps": 3,
            "gmg_postsweeps": 3,
            "gmg_coarsest_sweeps": 8,
            "n_points": int(levels[0]["n_points"]),
            "fes": levels[0]["fes"],
            "inner0": levels[0]["inner0"],
            "boundary0": levels[0]["boundary0"],
            "ghost0": levels[0]["ghost0"],
            "indices": jnp.asarray([], dtype=jnp.int32),
            "ghost_positions": jnp.asarray([], dtype=jnp.int32),
        }
    )


def _host_level(size: int, level_index: int) -> dict[str, object]:
    grid_i, grid_j = np.meshgrid(
        np.arange(1, size + 1, dtype=np.int32),
        np.arange(1, size + 1, dtype=np.int32),
        indexing="ij",
    )
    cart_i = grid_i.ravel()
    cart_j = grid_j.ravel()
    edge = (grid_i == 1) | (grid_i == size) | (grid_j == 1) | (grid_j == size)
    pinfo = np.where(edge.ravel(), 2, 1).astype(np.int32)
    inner0 = np.flatnonzero(pinfo == 1).astype(np.int32)
    boundary0 = np.flatnonzero(pinfo == 2).astype(np.int32)
    return {
        "level": level_index + 1,
        "n_points": int(cart_i.size),
        "n_boundary": int(boundary0.size),
        "spacing": np.asarray(1.0 / float(size - 1), dtype=np.float64),
        "cart_i": cart_i,
        "cart_j": cart_j,
        "pinfo": pinfo,
        "inner0": inner0,
        "fes": _field_equation_stencil_from_cells(cart_i, cart_j, pinfo),
        "boundary0": boundary0,
        "ghost0": np.asarray([], dtype=np.int32),
        "boundary_types": np.zeros((boundary0.size,), dtype=np.int32),
        "boundary_upstream0": np.zeros((boundary0.size,), dtype=np.int32),
        "boundary_upstream1": np.zeros((boundary0.size,), dtype=np.int32),
        "boundary_has_upstream1": np.zeros((boundary0.size,), dtype=bool),
    }


def _fine_to_coarse(fine_i: np.ndarray, fine_j: np.ndarray, n_coarse: int) -> np.ndarray:
    parent_i = np.floor_divide(fine_i - int(fine_i.min()), 2).astype(np.int32)
    parent_j = np.floor_divide(fine_j - int(fine_j.min()), 2).astype(np.int32)
    return (parent_i * int(np.sqrt(n_coarse)) + parent_j).astype(np.int32)


def _attach_inner_restriction(fine: dict[str, object], coarse: dict[str, object], fine_to_coarse: np.ndarray) -> None:
    fine_pinfo = np.asarray(fine["pinfo"], dtype=np.int32)
    coarse_pinfo = np.asarray(coarse["pinfo"], dtype=np.int32)
    fine_inner0 = np.flatnonzero(fine_pinfo == 1).astype(np.int32)
    fine_inner_rank = np.full((int(fine["n_points"]),), -1, dtype=np.int32)
    fine_inner_rank[fine_inner0] = np.arange(fine_inner0.size, dtype=np.int32)
    coarse_inner0 = np.flatnonzero(coarse_pinfo == 1).astype(np.int32)
    coarse_inner_rank = np.full((int(coarse["n_points"]),), -1, dtype=np.int32)
    coarse_inner_rank[coarse_inner0] = np.arange(coarse_inner0.size, dtype=np.int32)
    mapped = fine_to_coarse[fine_inner0]
    keep = coarse_inner_rank[mapped] >= 0
    counts = np.bincount(mapped[keep], minlength=int(coarse["n_points"])).astype(np.float64)
    fine["inner_restriction_fine0"] = fine_inner_rank[fine_inner0[keep]].astype(np.int32)
    fine["inner_restriction_coarse0"] = coarse_inner_rank[mapped[keep]].astype(np.int32)
    fine["inner_restriction_weights"] = (1.0 / counts[mapped[keep]]).astype(np.float64)


def _operator_levels(static, *, batch_size: int):
    levels = static.field_solver_arrays["gmg_hierarchy"]
    co_levels = tuple(jnp.ones((int(level["n_points"]),), dtype=jnp.float64) for level in levels)
    xi_levels = tuple(jnp.ones((int(level["inner0"].shape[0]),), dtype=jnp.float64) for level in levels)
    lambda_levels = tuple(jnp.ones((int(level["inner0"].shape[0]),), dtype=jnp.float64) for level in levels)
    levels_one = build_operator_hierarchy_from_components(co_levels, xi_levels, lambda_levels, static)
    return tuple(
        {
            "coeffs": jnp.broadcast_to(level["coeffs"], (batch_size,) + level["coeffs"].shape),
            "diag": jnp.broadcast_to(level["diag"], (batch_size,) + level["diag"].shape),
        }
        for level in levels_one
    )
