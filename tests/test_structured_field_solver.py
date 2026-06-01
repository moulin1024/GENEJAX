from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from genejax.io.state import FieldState, SimulationState, SpeciesState
from genejax.jax._stencils import vp_terms_mu
from genejax.jax.field_assembly import (
    assemble_field_operator,
    assemble_field_operator_hierarchy_from_components,
    restrict_field_co_levels,
)
from genejax.jax.operators import (
    collision_moments,
    dynamic_rhs,
    field_inputs_kernel,
    ohms_inputs_kernel,
)
from genejax.numerics.gmg_linear_solves import build_operator_hierarchy_from_components
from genejax.numerics.gmg_linear_solves.jax import (
    _field_matvec_matrix_free_batched,
    solve_field_operator_gmg_batched,
)
from genejax.numerics.gmg_linear_solves.structured_jax import (
    StructuredFieldJShardingConfig,
    _coeffs_to_dense_batched,
    _field_values_to_dense_batched,
    _jsharded_split_levels,
    compressed_distribution_to_structured_tiles,
    compressed_fields_to_structured_tiles,
    solve_field_operator_gmg_structured_batched,
    solve_field_operator_gmg_structured_jsharded_batched,
    solve_field_operator_gmg_structured_tile_batched,
    structured_distribution_to_compressed,
    structured_field_jsharded_matvec_batched,
    structured_field_matvec_batched,
    structured_field_operator_residual_batched,
    structured_tiles_to_compressed_fields,
    validate_structured_j_sharding,
)
from genejax.workflows.jax_runtime import from_jax_state, to_jax_state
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


def test_structured_solver_matches_compressed_gmg_on_small_system() -> None:
    static = _structured_static((9, 5, 3))
    level_operators = _operator_levels(static, batch_size=2)
    coeffs = level_operators[0]["coeffs"]
    diag = level_operators[0]["diag"]
    n_points = int(static.field_solver_arrays["n_points"])
    base = jnp.arange(2 * n_points, dtype=jnp.float64).reshape((2, n_points))
    x_exact = jnp.sin(0.11 * (base + 1.0))
    rhs = _field_matvec_matrix_free_batched(coeffs, x_exact, static)

    solve_kwargs = dict(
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
    compressed_solution, compressed_diag = jax.jit(
        lambda: solve_field_operator_gmg_batched(coeffs, rhs, diag, static, **solve_kwargs)
    )()
    structured_solution, structured_diag = jax.jit(
        lambda: solve_field_operator_gmg_structured_batched(coeffs, rhs, diag, static, **solve_kwargs)
    )()
    jax.block_until_ready((compressed_solution, structured_solution))

    np.testing.assert_allclose(
        np.asarray(structured_solution),
        np.asarray(compressed_solution),
        rtol=1.0e-8,
        atol=1.0e-8,
    )
    structured_residual = structured_field_operator_residual_batched(coeffs, structured_solution, rhs, static)
    compressed_residual = _field_matvec_matrix_free_batched(coeffs, structured_solution, static) - rhs
    np.testing.assert_allclose(
        np.asarray(structured_residual),
        np.asarray(compressed_residual),
        rtol=1.0e-10,
        atol=1.0e-10,
    )
    assert int(np.asarray(structured_diag["iterations"])) <= 30
    assert int(np.asarray(compressed_diag["iterations"])) <= 30


def test_structured_jsharded_matvec_gathers_to_full_matvec() -> None:
    static = _structured_static((16, 8, 4))
    level_operators = _dense_operator_levels(static, batch_size=2)
    coeffs = level_operators[0]["coeffs"]
    x = jnp.sin(0.07 * jnp.arange(2 * 16 * 16, dtype=jnp.float64).reshape((2, 16, 16)))

    full = structured_field_matvec_batched(
        coeffs,
        structured_tiles_to_compressed_fields(x, static),
        static,
        0,
        level_operators=level_operators,
    )
    sharded = structured_field_jsharded_matvec_batched(
        coeffs,
        x,
        static,
        StructuredFieldJShardingConfig(4, use_shard_map=False),
    )

    np.testing.assert_allclose(
        np.asarray(sharded),
        np.asarray(compressed_fields_to_structured_tiles(full, static)),
        rtol=0.0,
        atol=1.0e-12,
    )


def test_structured_jsharded_solver_matches_unsharded_tile_solver() -> None:
    static = _structured_static((16, 8, 4))
    level_operators = _dense_operator_levels(static, batch_size=1)
    coeffs = level_operators[0]["coeffs"]
    diag = level_operators[0]["diag"]
    x_exact = jnp.sin(0.1 * jnp.arange(16 * 16, dtype=jnp.float64).reshape((1, 16, 16)))
    rhs = structured_field_jsharded_matvec_batched(
        coeffs,
        x_exact,
        static,
        StructuredFieldJShardingConfig(4, use_shard_map=False),
    )
    solve_kwargs = dict(
        level_operators=level_operators,
        x0=jnp.zeros_like(x_exact),
        tol=1.0e-10,
        atol=1.0e-12,
        maxiter=60,
        preconditioner_precision="fp32",
        gmg_presweeps=3,
        gmg_postsweeps=3,
        gmg_coarsest_sweeps=8,
    )

    unsharded_solution, unsharded_diag = solve_field_operator_gmg_structured_tile_batched(
        coeffs,
        rhs,
        diag,
        static,
        **solve_kwargs,
    )
    for n_shards in (1, 2, 4):
        sharded_solution, sharded_diag = solve_field_operator_gmg_structured_jsharded_batched(
            coeffs,
            rhs,
            diag,
            static,
            StructuredFieldJShardingConfig(n_shards, use_shard_map=False),
            **solve_kwargs,
        )
        np.testing.assert_allclose(
            np.asarray(sharded_solution),
            np.asarray(unsharded_solution),
            rtol=1.0e-6,
            atol=1.0e-6,
        )
        assert float(np.asarray(sharded_diag["max_relative_residual"])) < 1.0e-9
        assert int(np.asarray(sharded_diag["iterations"])) <= 60
    assert int(np.asarray(unsharded_diag["iterations"])) <= 60


def test_structured_jsharded_validation_and_coverage() -> None:
    static = _structured_static((16, 8, 4))
    config = StructuredFieldJShardingConfig(4, use_shard_map=False)
    validate_structured_j_sharding(static, config)

    levels = _dense_operator_levels(static, batch_size=1)
    split_levels = _jsharded_split_levels(levels, static, config)
    for level, split in zip(static.field_solver_arrays["gmg_hierarchy"], split_levels, strict=True):
        active = np.asarray(level["structured"]["point_index0"] >= 0)
        split_active = np.asarray(split["active_mask"])
        assert int(split_active.sum()) == int(active.sum())
        assert split_active.shape[0] == 4

    with np.testing.assert_raises_regex(ValueError, "divisible"):
        validate_structured_j_sharding(_structured_static((9, 5, 3)), StructuredFieldJShardingConfig(2))
    with np.testing.assert_raises_regex(ValueError, "2x coarsening"):
        validate_structured_j_sharding(_structured_static((12, 6, 4)), StructuredFieldJShardingConfig(2))


def test_structured_distribution_roundtrip_exact() -> None:
    static = _structured_static((5, 3))
    n_points = int(static.field_solver_arrays["n_points"])
    values = jnp.arange(2 * 3 * n_points * 4 * 2, dtype=jnp.float64).reshape((2, 3, n_points, 4, 2))

    tiled = compressed_distribution_to_structured_tiles(values, static)
    roundtrip = structured_distribution_to_compressed(tiled, static)

    np.testing.assert_array_equal(np.asarray(roundtrip), np.asarray(values))


def test_to_jax_state_structured_field_layout_roundtrips_to_compressed() -> None:
    context = _host_context_for_state_roundtrip()
    n_phi = int(context.run.mesh.n_points_phi)
    n_mesh = int(context.metadata["field_mesh"]["cart_i"].size)
    state = SimulationState(
        time=0.25,
        step_index=7,
        fields=FieldState(
            phi=np.arange(n_phi * n_mesh, dtype=np.float64).reshape((n_phi, n_mesh)),
            apar=1.0 + np.arange(n_phi * n_mesh, dtype=np.float64).reshape((n_phi, n_mesh)),
            bpar=2.0 + np.arange(n_phi * n_mesh, dtype=np.float64).reshape((n_phi, n_mesh)),
        ),
        species=(
            SpeciesState(
                name="ion",
                distribution=np.arange(n_phi * n_mesh * 3 * 2, dtype=np.float64).reshape((n_phi, n_mesh, 3, 2)),
            ),
        ),
        metadata={},
    )

    jax_state = to_jax_state(state, context, field_layout="structured")
    assert jax_state.phi.shape == (n_phi, 3, 4)
    assert jax_state.apar.shape == (n_phi, 3, 4)
    assert jax_state.bpar.shape == (n_phi, 3, 4)
    assert jax_state.f.shape == (n_phi, 1, n_mesh, 3, 2)

    roundtrip = from_jax_state(jax_state, context)
    np.testing.assert_array_equal(roundtrip.fields.phi, state.fields.phi)
    np.testing.assert_array_equal(roundtrip.fields.apar, state.fields.apar)
    np.testing.assert_array_equal(roundtrip.fields.bpar, state.fields.bpar)
    np.testing.assert_array_equal(roundtrip.species[0].distribution, state.species[0].distribution)
    assert roundtrip.metadata["field_layout"] == "structured"
    assert roundtrip.metadata["distribution_layout"] == "compressed"


def test_vp_terms_mu_uses_last_axis_for_structured_tiles() -> None:
    tile = jnp.sin(0.13 * jnp.arange(3 * 4 * 5, dtype=jnp.float64)).reshape((3, 4, 5))
    compressed = tile.reshape((-1, tile.shape[-1]))

    comp_d, comp_h = vp_terms_mu(compressed, 0.25, 0.07, with_hyp_vp=True)
    tile_d, tile_h = vp_terms_mu(tile, 0.25, 0.07, with_hyp_vp=True)

    np.testing.assert_allclose(np.asarray(tile_d.reshape(comp_d.shape)), np.asarray(comp_d), rtol=0.0, atol=1.0e-12)
    np.testing.assert_allclose(np.asarray(tile_h.reshape(comp_h.shape)), np.asarray(comp_h), rtol=0.0, atol=1.0e-12)


def test_structured_field_assembly_matches_compressed() -> None:
    static = _structured_static((5, 3))
    n_points = int(static.field_solver_arrays["n_points"])
    inner_size = int(static.field_solver_arrays["inner0"].shape[0])
    co = 1.0 + 0.01 * jnp.arange(n_points, dtype=jnp.float64)
    source = jnp.sin(0.2 * jnp.arange(n_points, dtype=jnp.float64))
    xi = 0.7 + 0.01 * jnp.arange(inner_size, dtype=jnp.float64)
    lambda_ = 1.1 + 0.02 * jnp.arange(inner_size, dtype=jnp.float64)
    co_tile = compressed_fields_to_structured_tiles(co[None, :], static)[0]
    source_tile = compressed_fields_to_structured_tiles(source[None, :], static)[0]

    coeffs, rhs, diag = assemble_field_operator(co, xi, lambda_, source, static)
    tile_coeffs, tile_rhs, tile_diag = assemble_field_operator(co_tile, xi, lambda_, source_tile, static)

    structured = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]
    np.testing.assert_allclose(
        np.asarray(tile_coeffs[structured["inner_i"], structured["inner_j"], :]),
        np.asarray(coeffs),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(structured_tiles_to_compressed_fields(tile_rhs[None, ...], static)[0]),
        np.asarray(rhs),
        rtol=1.0e-12,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(
        np.asarray(structured_tiles_to_compressed_fields(tile_diag[None, ...], static)[0]),
        np.asarray(diag),
        rtol=1.0e-12,
        atol=1.0e-12,
    )


def test_structured_field_hierarchy_assembly_uses_tile_levels() -> None:
    static = _structured_static((5, 3))
    n_points = int(static.field_solver_arrays["n_points"])
    co = 1.0 + 0.01 * jnp.arange(n_points, dtype=jnp.float64)
    co_tile = compressed_fields_to_structured_tiles(co[None, :], static)[0]
    co_levels = restrict_field_co_levels(co_tile, static)
    xi_levels = tuple(
        jnp.ones((int(level["inner0"].shape[0]),), dtype=jnp.float64)
        for level in static.field_solver_arrays["gmg_hierarchy"]
    )
    lambda_levels = tuple(
        jnp.ones((int(level["inner0"].shape[0]),), dtype=jnp.float64)
        for level in static.field_solver_arrays["gmg_hierarchy"]
    )
    source = jnp.zeros_like(co_tile)

    coeffs, rhs, diag, levels = assemble_field_operator_hierarchy_from_components(
        co_levels,
        xi_levels,
        lambda_levels,
        source,
        static,
    )

    assert coeffs.shape[-3:] == (5, 5, 5)
    assert rhs.shape[-2:] == (5, 5)
    assert diag.shape[-2:] == (5, 5)
    assert levels[1]["coeffs"].shape[-3:] == (3, 3, 5)


def test_structured_field_input_kernel_matches_compressed() -> None:
    static = _structured_static((5, 3))
    arrays = _field_input_arrays(static)
    f = _sample_distribution(static)
    tiled_f = compressed_distribution_to_structured_tiles(f, static)

    compressed = field_inputs_kernel(f, arrays)
    structured = field_inputs_kernel(tiled_f, arrays)

    for compressed_value, structured_value in zip(compressed, structured, strict=True):
        np.testing.assert_allclose(
            np.asarray(structured_tiles_to_compressed_fields(structured_value, static)),
            np.asarray(compressed_value),
            rtol=1.0e-12,
            atol=1.0e-12,
        )


def test_structured_ohm_kernel_matches_compressed() -> None:
    static = _structured_static((5, 3))
    arrays = _ohms_arrays(static)
    f = _sample_distribution(static)
    dfdvp = 0.13 * f
    pre_dynamic = -0.07 * f
    tiled_dfdvp = compressed_distribution_to_structured_tiles(dfdvp, static)
    tiled_pre_dynamic = compressed_distribution_to_structured_tiles(pre_dynamic, static)

    compressed = ohms_inputs_kernel(pre_dynamic, dfdvp, arrays)
    structured = ohms_inputs_kernel(tiled_pre_dynamic, tiled_dfdvp, arrays)

    for compressed_value, structured_value in zip(compressed, structured, strict=True):
        np.testing.assert_allclose(
            np.asarray(structured_tiles_to_compressed_fields(structured_value, static)),
            np.asarray(compressed_value),
            rtol=1.0e-12,
            atol=1.0e-12,
        )


def test_structured_dynamic_rhs_matches_compressed() -> None:
    static = _structured_static((5, 3))
    static = SimpleNamespace(**{**static.__dict__, "field_input_arrays": _field_input_arrays(static)})
    f = _sample_distribution(static)
    epar = jnp.sin(jnp.arange(int(static.field_solver_arrays["n_points"]), dtype=jnp.float64))[None, :]
    epar = jnp.broadcast_to(epar, (f.shape[0], epar.shape[1]))
    tiled_f = compressed_distribution_to_structured_tiles(f, static)
    tiled_epar = compressed_distribution_to_structured_tiles(epar[..., :, None, None], static)[..., 0, 0]

    compressed = dynamic_rhs(f, epar, static)
    structured = dynamic_rhs(tiled_f, tiled_epar, static)

    np.testing.assert_allclose(
        np.asarray(structured_distribution_to_compressed(structured, static)),
        np.asarray(compressed),
        rtol=1.0e-12,
        atol=1.0e-12,
    )


def test_structured_collision_moments_match_compressed() -> None:
    static = _structured_static((5, 3))
    static = SimpleNamespace(
        **{
            **static.__dict__,
            "collision_arrays": _collision_arrays(static),
            "collision_params": _collision_params(),
        }
    )
    f = _sample_distribution(static)
    tiled_f = compressed_distribution_to_structured_tiles(f, static)

    compressed = collision_moments(f, static)
    structured = collision_moments(tiled_f, static)
    local_i = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]["local_i"]
    local_j = static.field_solver_arrays["gmg_hierarchy"][0]["structured"]["local_j"]

    np.testing.assert_allclose(
        np.asarray(structured[:, local_i, local_j, :, :]),
        np.asarray(compressed),
        rtol=1.0e-12,
        atol=1.0e-12,
    )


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
            "spacing_f": levels[0]["spacing"],
            "fes": levels[0]["fes"],
            "inner0": levels[0]["inner0"],
            "boundary0": levels[0]["boundary0"],
            "boundary_rhs": jnp.zeros((int(levels[0]["boundary0"].shape[0]),), dtype=jnp.float64),
            "ghost0": levels[0]["ghost0"],
            "indices": jnp.asarray([], dtype=jnp.int32),
            "ghost_positions": jnp.asarray([], dtype=jnp.int32),
        }
    )


def _host_context_for_state_roundtrip():
    return SimpleNamespace(
        run=SimpleNamespace(
            mesh=SimpleNamespace(n_points_phi=2),
            species=(SimpleNamespace(name="ion"),),
        ),
        metadata={
            "field_mesh": {
                "cart_i": np.asarray([2, 2, 3, 4], dtype=np.int32),
                "cart_j": np.asarray([5, 7, 6, 8], dtype=np.int32),
            }
        },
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


def _dense_operator_levels(static, *, batch_size: int):
    levels = _operator_levels(static, batch_size=batch_size)
    return tuple(
        {
            "coeffs": _coeffs_to_dense_batched(level["coeffs"], static.field_solver_arrays["gmg_hierarchy"][index]),
            "diag": _field_values_to_dense_batched(
                level["diag"],
                static.field_solver_arrays["gmg_hierarchy"][index]["structured"],
            ),
        }
        for index, level in enumerate(levels)
    )


def _sample_distribution(static):
    n_phi = 2
    n_sp = 2
    n_points = int(static.field_solver_arrays["n_points"])
    n_vp = 5
    n_mu = 3
    base = jnp.arange(n_phi * n_sp * n_points * n_vp * n_mu, dtype=jnp.float64)
    return 0.01 + jnp.sin(0.03 * base).reshape((n_phi, n_sp, n_points, n_vp, n_mu))


def _field_input_arrays(static):
    n_points = int(static.field_solver_arrays["n_points"])
    return {
        **_mesh_factor_arrays(static),
        "vp": jnp.linspace(-1.0, 1.0, 5, dtype=jnp.float64),
        "mu": jnp.linspace(0.1, 0.7, 3, dtype=jnp.float64),
        "vp_weights": jnp.linspace(0.2, 0.6, 5, dtype=jnp.float64),
        "mu_weights": jnp.linspace(0.3, 0.5, 3, dtype=jnp.float64),
        "charge": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
        "mass": jnp.asarray([2.0, 1.0], dtype=jnp.float64),
        "temp_scaling": jnp.asarray([1.3, 0.8], dtype=jnp.float64),
        "prefac_co_qn": jnp.asarray([0.4, 0.7], dtype=jnp.float64),
        "prefac_b_amp": jnp.asarray([0.2, -0.3], dtype=jnp.float64),
        "prefac_b_bpar": jnp.asarray([-0.1, -0.2], dtype=jnp.float64),
        "prefac_bps": jnp.asarray([0.5, -0.4], dtype=jnp.float64),
        "structured": static.field_solver_arrays["gmg_hierarchy"][0]["structured"],
        "is_compute": jnp.ones((n_points,), dtype=jnp.float64),
    }


def _ohms_arrays(static):
    return {
        **_mesh_factor_arrays(static),
        "lambda_prefactors": jnp.asarray([0.6, -0.4], dtype=jnp.float64),
        "b_prefactors": jnp.asarray([0.2, 0.9], dtype=jnp.float64),
        "prefac_bps": jnp.asarray([0.5, -0.4], dtype=jnp.float64),
        "vp": jnp.linspace(-1.0, 1.0, 5, dtype=jnp.float64),
        "vp_weights": jnp.linspace(0.2, 0.6, 5, dtype=jnp.float64),
        "mu_weights": jnp.linspace(0.3, 0.5, 3, dtype=jnp.float64),
        "not_in_target": jnp.ones((int(static.field_solver_arrays["n_points"]),), dtype=jnp.float64),
        "structured": static.field_solver_arrays["gmg_hierarchy"][0]["structured"],
    }


def _collision_arrays(static):
    return {
        **_mesh_factor_arrays(static),
        "vp": jnp.linspace(-1.0, 1.0, 5, dtype=jnp.float64),
        "mu": jnp.linspace(0.1, 0.7, 3, dtype=jnp.float64),
        "vp_weights": jnp.linspace(0.2, 0.6, 5, dtype=jnp.float64),
        "mu_weights": jnp.linspace(0.3, 0.5, 3, dtype=jnp.float64),
        "mass": jnp.asarray([2.0, 1.0], dtype=jnp.float64),
        "charge": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
        "temp_scaling": jnp.asarray([1.3, 0.8], dtype=jnp.float64),
        "structured": static.field_solver_arrays["gmg_hierarchy"][0]["structured"],
    }


def _collision_params():
    return {
        "rho_over_l": jnp.asarray(0.17, dtype=jnp.float64),
        "dens_floor": jnp.asarray(1.0e-8, dtype=jnp.float64),
        "temp_floor": jnp.asarray(1.0e-8, dtype=jnp.float64),
        "electron_index": jnp.asarray(1, dtype=jnp.int32),
    }


def _mesh_factor_arrays(static):
    n_points = int(static.field_solver_arrays["n_points"])
    x = jnp.arange(n_points, dtype=jnp.float64)
    return {
        "jacobian": 1.2 + 0.01 * x,
        "abs_b": 1.1 + 0.02 * x,
        "curl_normb_y": 0.05 + 0.001 * x,
        "is_compute": jnp.ones((n_points,), dtype=jnp.float64),
    }
