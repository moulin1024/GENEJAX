from __future__ import annotations

import numpy as np

from genejax_refactor.field_solver.equations import (
    assemble_ohm_request,
    build_field_equation_caches,
)
from genejax_refactor.field_solver.hierarchy import jaxify_hierarchy, make_static_from_levels
from genejax_refactor.field_solver.inputs import MaxwellFieldInputs
from genejax_refactor.field_solver.ohm import (
    build_ohm_inputs_from_dfdvp,
    build_ohm_inputs_from_distribution,
    build_ohm_inputs_from_kinetic_pre_dynamic,
    centered_vp_derivative_4th,
)
from genejax_refactor.field_solver.operators import field_matvec_batched
from genejax_refactor.field_solver.stage import GMGPolicy, solve_field_stage
from genejax_refactor.field_solver.validation.annulus_mms import (
    AnnulusMMSConfig,
    build_annulus_hierarchy,
    coefficient_values,
)
from genejax_refactor.kinetic import KineticRHSComponents


def test_ohm_inputs_match_reference_and_distribution_derivative() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    arrays = _ohm_arrays(jnp)
    distribution = (
        jnp.arange(2 * 2 * 3 * 5 * 4, dtype=jnp.float64).reshape((2, 2, 3, 5, 4)) * 1.0e-3
        + 0.5
    )
    pre_dynamic_rhs = 0.125 * distribution
    dfdvp = centered_vp_derivative_4th(distribution, arrays["vp"])

    from_dfdvp = build_ohm_inputs_from_dfdvp(pre_dynamic_rhs, dfdvp, arrays)
    from_distribution = build_ohm_inputs_from_distribution(distribution, pre_dynamic_rhs, arrays)
    expected = _reference_ohm_inputs(
        np.asarray(pre_dynamic_rhs),
        np.asarray(dfdvp),
        {key: np.asarray(value) for key, value in arrays.items()},
    )

    np.testing.assert_allclose(np.asarray(from_dfdvp.lambda_ohm), expected.lambda_ohm, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(np.asarray(from_dfdvp.b_ohm), expected.b_ohm, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(np.asarray(from_distribution.lambda_ohm), np.asarray(from_dfdvp.lambda_ohm))
    np.testing.assert_allclose(np.asarray(from_distribution.b_ohm), np.asarray(from_dfdvp.b_ohm))
    assert np.all(np.asarray(from_dfdvp.lambda_ohm)[:, 1] == 1.0)
    assert np.all(np.asarray(from_dfdvp.b_ohm)[:, 1] == 0.0)
    assert np.all(np.asarray(from_dfdvp.lambda_ohm)[:, 2] == 0.0)


def test_ohm_inputs_accept_typed_pre_dynamic_rhs() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    arrays = _ohm_arrays(jnp)
    distribution = (
        jnp.arange(2 * 2 * 3 * 5 * 4, dtype=jnp.float64).reshape((2, 2, 3, 5, 4)) * 1.0e-3
        + 0.5
    )
    pre_dynamic_rhs = 0.125 * distribution
    typed_pre_dynamic = KineticRHSComponents(pre_dynamic=pre_dynamic_rhs)

    from_adapter = build_ohm_inputs_from_kinetic_pre_dynamic(distribution, typed_pre_dynamic, arrays)
    direct = build_ohm_inputs_from_distribution(distribution, pre_dynamic_rhs, arrays)

    np.testing.assert_allclose(np.asarray(from_adapter.lambda_ohm), np.asarray(direct.lambda_ohm))
    np.testing.assert_allclose(np.asarray(from_adapter.b_ohm), np.asarray(direct.b_ohm))


def test_ohm_inputs_reject_missing_typed_pre_dynamic_rhs() -> None:
    import jax.numpy as jnp
    import pytest

    with pytest.raises(ValueError, match="pre_dynamic"):
        build_ohm_inputs_from_kinetic_pre_dynamic(
            jnp.ones((1, 1, 1, 2, 1)),
            KineticRHSComponents(),
            {},
        )


def test_dynamic_ohm_inputs_feed_field_stage() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    config = AnnulusMMSConfig(n=32, levels=3)
    host_levels = build_annulus_hierarchy(config)
    levels = jaxify_hierarchy(tuple(host_levels), jnp)
    static = make_static_from_levels(levels, jnp, presweeps=4, postsweeps=4, coarsest_sweeps=20)
    jacobian = jnp.asarray(coefficient_values(host_levels[0], config), dtype=jnp.float64)
    not_in_target = jnp.ones_like(jacobian)
    caches = build_field_equation_caches(jacobian, not_in_target, static, rho_over_l=1.0)
    n_points = int(static.field_solver_arrays["n_points"])
    boundary0 = static.field_solver_arrays["boundary0"]
    exact = jnp.sin(jnp.linspace(0.0, 3.0, n_points, dtype=jnp.float64))[None, :]
    exact = exact.at[:, boundary0].set(0.0)
    zero = jnp.zeros((n_points,), dtype=jnp.float64)
    ohm_template = assemble_ohm_request(zero, zero, static, caches)
    ohm_rhs = field_matvec_batched(_broadcast_operator(ohm_template.coeffs, exact.shape[:1], jnp), exact, static)

    ohm_inputs = build_ohm_inputs_from_dfdvp(
        jnp.zeros((1, 1, n_points, 2, 2), dtype=jnp.float64),
        jnp.zeros((1, 1, n_points, 2, 2), dtype=jnp.float64),
        {
            "lambda_prefactors": jnp.asarray([0.0], dtype=jnp.float64),
            "b_prefactors": jnp.asarray([0.0], dtype=jnp.float64),
            "prefac_bps": jnp.asarray([0.0], dtype=jnp.float64),
            "abs_b": jnp.ones((n_points,), dtype=jnp.float64),
            "curl_normb_y": jnp.zeros((n_points,), dtype=jnp.float64),
            "is_compute": jnp.ones((n_points,), dtype=jnp.float64),
            "not_in_target": jnp.ones((n_points,), dtype=jnp.float64),
            "vp": jnp.asarray([-0.5, 0.5], dtype=jnp.float64),
            "vp_weights": jnp.asarray([1.0, 1.0], dtype=jnp.float64),
            "mu_weights": jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        },
    )
    ohm_inputs = type(ohm_inputs)(lambda_ohm=ohm_inputs.lambda_ohm, b_ohm=ohm_rhs)
    outputs = solve_field_stage(
        MaxwellFieldInputs(
            co_qn=jnp.broadcast_to(jacobian, exact.shape),
            b_qn=jnp.zeros_like(exact),
            b_amps_law=jnp.zeros_like(exact),
            b_bpar=jnp.zeros_like(exact),
        ),
        static,
        caches,
        ohm_inputs=ohm_inputs,
        policy=GMGPolicy(tol=1.0e-8, atol=1.0e-12, maxiter=80),
    )

    inner0 = np.asarray(static.field_solver_arrays["inner0"])
    np.testing.assert_allclose(np.asarray(outputs.epar[:, inner0]), np.asarray(exact[:, inner0]), rtol=1.0e-6, atol=1.0e-6)


def _ohm_arrays(jnp):
    return {
        "lambda_prefactors": jnp.asarray([0.6, 0.7], dtype=jnp.float64),
        "b_prefactors": jnp.asarray([-0.3, 0.4], dtype=jnp.float64),
        "prefac_bps": jnp.asarray([0.01, -0.02], dtype=jnp.float64),
        "abs_b": jnp.asarray([1.0, 1.1, 1.2], dtype=jnp.float64),
        "curl_normb_y": jnp.asarray([0.01, -0.02, 0.03], dtype=jnp.float64),
        "is_compute": jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float64),
        "not_in_target": jnp.asarray([1.0, 0.0, 1.0], dtype=jnp.float64),
        "vp": jnp.linspace(-1.0, 1.0, 5, dtype=jnp.float64),
        "vp_weights": jnp.ones((5,), dtype=jnp.float64) * 0.2,
        "mu_weights": jnp.ones((4,), dtype=jnp.float64) * 0.15,
    }


def _broadcast_operator(coeffs, batch_shape: tuple[int, ...], jnp):
    if isinstance(coeffs, dict):
        return {
            key: value if key.endswith("_base") else jnp.broadcast_to(value, batch_shape + value.shape)
            for key, value in coeffs.items()
        }
    return jnp.broadcast_to(coeffs, batch_shape + coeffs.shape)


def _reference_ohm_inputs(pre_dynamic_rhs: np.ndarray, dfdvp: np.ndarray, arrays: dict[str, np.ndarray]):
    weights = np.pi * arrays["vp_weights"][:, None] * arrays["mu_weights"][None, :]
    weights_vp = weights * arrays["vp"][:, None]
    weights_vp2 = weights_vp * arrays["vp"][:, None]

    def reduce(values, species_weights, velocity_weights, species_factor=None):
        if species_factor is None:
            return np.einsum("s,vl,psmvl->pm", species_weights, velocity_weights, values, optimize=True)
        return np.einsum(
            "s,s,vl,psmvl->pm",
            species_weights,
            species_factor,
            velocity_weights,
            values,
            optimize=True,
        )

    lambda_base = reduce(dfdvp, arrays["lambda_prefactors"], weights_vp)
    lambda_curl = reduce(dfdvp, arrays["lambda_prefactors"], weights_vp2, arrays["prefac_bps"])
    b_base = reduce(pre_dynamic_rhs, arrays["b_prefactors"], weights_vp)
    b_curl = reduce(pre_dynamic_rhs, arrays["b_prefactors"], weights_vp2, arrays["prefac_bps"])
    lambda_full = arrays["abs_b"][None, :] * lambda_base + arrays["curl_normb_y"][None, :] * lambda_curl
    lambda_full = np.where(arrays["is_compute"][None, :] == 1.0, lambda_full, 0.0)
    lambda_full = np.where(
        (arrays["is_compute"][None, :] != 1.0) & (arrays["not_in_target"][None, :] == 0.0),
        1.0,
        lambda_full,
    )
    b_full = arrays["abs_b"][None, :] * b_base + arrays["curl_normb_y"][None, :] * b_curl
    b_full = np.where(arrays["is_compute"][None, :] == 1.0, b_full, 0.0)
    from genejax_refactor.field_solver.inputs.types import OhmInputs

    return OhmInputs(lambda_ohm=lambda_full, b_ohm=b_full)
