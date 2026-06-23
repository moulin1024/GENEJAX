from __future__ import annotations

import numpy as np

from genejax_refactor.field_solver.equations import (
    assemble_ampere_request,
    assemble_quasineutrality_request,
    build_field_equation_caches,
)
from genejax_refactor.field_solver.hierarchy import jaxify_hierarchy, make_static_from_levels
from genejax_refactor.field_solver.inputs import (
    build_maxwell_field_inputs,
    build_maxwell_field_inputs_vp_streaming,
    build_ohm_inputs,
)
from genejax_refactor.field_solver.validation.annulus_mms import (
    AnnulusMMSConfig,
    build_annulus_hierarchy,
    coefficient_values,
)


def test_maxwell_field_inputs_match_reference_and_feed_equations() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    arrays = _field_input_arrays(jnp)
    distribution = (
        jnp.arange(2 * 2 * 3 * 4 * 3, dtype=jnp.float64).reshape((2, 2, 3, 4, 3)) * 1.0e-3
        + 0.25
    )

    inputs = build_maxwell_field_inputs(distribution, arrays)
    expected = _reference_maxwell_inputs(np.asarray(distribution), {key: np.asarray(value) for key, value in arrays.items()})

    np.testing.assert_allclose(np.asarray(inputs.co_qn), expected.co_qn, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(np.asarray(inputs.b_qn), expected.b_qn, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(np.asarray(inputs.b_amps_law), expected.b_amps_law, rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(np.asarray(inputs.b_bpar), expected.b_bpar, rtol=1.0e-12, atol=1.0e-12)
    assert np.all(np.asarray(inputs.b_qn)[:, 1] == 0.0)
    assert np.all(np.asarray(inputs.b_amps_law)[:, 1] == 0.0)

    config = AnnulusMMSConfig(n=8, levels=2)
    host_levels = build_annulus_hierarchy(config)
    levels = jaxify_hierarchy(tuple(host_levels), jnp)
    static = make_static_from_levels(levels, jnp)
    jacobian = jnp.asarray(coefficient_values(host_levels[0], config), dtype=jnp.float64)
    not_in_target = jnp.ones_like(jacobian)
    caches = build_field_equation_caches(jacobian, not_in_target, static, rho_over_l=0.3)
    n_points = int(static.field_solver_arrays["n_points"])
    field_inputs = build_maxwell_field_inputs(
        jnp.ones((1, 2, n_points, 2, 2), dtype=jnp.float64),
        {
            "jacobian": jacobian,
            "abs_b": jnp.ones((n_points,), dtype=jnp.float64),
            "curl_normb_y": jnp.zeros((n_points,), dtype=jnp.float64),
            "is_compute": jnp.ones((n_points,), dtype=jnp.float64),
            "charge": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
            "prefac_co_qn": jnp.asarray([0.2, 0.3], dtype=jnp.float64),
            "prefac_b_amp": jnp.asarray([0.4, 0.5], dtype=jnp.float64),
            "prefac_b_bpar": jnp.asarray([-0.1, -0.2], dtype=jnp.float64),
            "prefac_bps": jnp.asarray([0.0, 0.0], dtype=jnp.float64),
            "vp": jnp.asarray([-0.5, 0.5], dtype=jnp.float64),
            "mu": jnp.asarray([0.25, 0.75], dtype=jnp.float64),
            "vp_weights": jnp.asarray([1.0, 1.0], dtype=jnp.float64),
            "mu_weights": jnp.asarray([1.0, 1.0], dtype=jnp.float64),
        },
    )
    qn_request = assemble_quasineutrality_request(field_inputs.co_qn[0], field_inputs.b_qn[0], static, caches)
    amp_request = assemble_ampere_request(field_inputs.b_amps_law[0], static, caches)

    assert qn_request.equation == "quasineutrality"
    assert amp_request.equation == "ampere"
    assert qn_request.rhs.shape == (n_points,)
    assert amp_request.rhs.shape == (n_points,)


def test_ohm_inputs_wrap_precomputed_buffers() -> None:
    import jax.numpy as jnp

    lambda_ohm = jnp.ones((2, 3))
    b_ohm = jnp.zeros((2, 3))
    inputs = build_ohm_inputs(lambda_ohm, b_ohm)

    assert inputs.lambda_ohm is lambda_ohm
    assert inputs.b_ohm is b_ohm


def test_vp_streaming_maxwell_field_inputs_match_default_builder() -> None:
    import jax.numpy as jnp

    arrays = _field_input_arrays(jnp)
    distribution = (
        jnp.arange(3 * 2 * 3 * 4 * 3, dtype=jnp.float64).reshape((3, 2, 3, 4, 3)) * 1.0e-3
        + 0.125
    )

    expected = build_maxwell_field_inputs(distribution, arrays)
    actual = build_maxwell_field_inputs_vp_streaming(distribution, arrays)

    np.testing.assert_allclose(np.asarray(actual.co_qn), np.asarray(expected.co_qn), rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(np.asarray(actual.b_qn), np.asarray(expected.b_qn), rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(np.asarray(actual.b_amps_law), np.asarray(expected.b_amps_law), rtol=1.0e-12, atol=1.0e-12)
    np.testing.assert_allclose(np.asarray(actual.b_bpar), np.asarray(expected.b_bpar), rtol=1.0e-12, atol=1.0e-12)


def _field_input_arrays(jnp):
    return {
        "jacobian": jnp.asarray([0.9, 1.0, 1.1], dtype=jnp.float64),
        "abs_b": jnp.asarray([1.0, 1.1, 1.2], dtype=jnp.float64),
        "curl_normb_y": jnp.asarray([0.01, -0.02, 0.03], dtype=jnp.float64),
        "is_compute": jnp.asarray([1.0, 0.0, 1.0], dtype=jnp.float64),
        "charge": jnp.asarray([1.0, -1.0], dtype=jnp.float64),
        "prefac_co_qn": jnp.asarray([0.2, 0.3], dtype=jnp.float64),
        "prefac_b_amp": jnp.asarray([0.4, 0.5], dtype=jnp.float64),
        "prefac_b_bpar": jnp.asarray([-0.1, -0.2], dtype=jnp.float64),
        "prefac_bps": jnp.asarray([0.01, -0.02], dtype=jnp.float64),
        "vp": jnp.linspace(-1.0, 1.0, 4, dtype=jnp.float64),
        "mu": jnp.linspace(0.1, 0.7, 3, dtype=jnp.float64),
        "vp_weights": jnp.ones((4,), dtype=jnp.float64) * 0.2,
        "mu_weights": jnp.ones((3,), dtype=jnp.float64) * 0.15,
    }


def _reference_maxwell_inputs(distribution: np.ndarray, arrays: dict[str, np.ndarray]):
    velocity_weight = np.pi * arrays["vp_weights"][:, None] * arrays["mu_weights"][None, :]
    weights = np.stack(
        [
            velocity_weight,
            arrays["vp"][:, None] * velocity_weight,
            (arrays["vp"] ** 2)[:, None] * velocity_weight,
            arrays["mu"][None, :] * velocity_weight,
            arrays["vp"][:, None] * arrays["mu"][None, :] * velocity_weight,
        ],
        axis=0,
    )
    moments = np.einsum("psmvl,kvl->psmk", distribution, weights, optimize=True)
    moment_0 = moments[..., 0]
    moment_vp = moments[..., 1]
    moment_vp2 = moments[..., 2]
    moment_mu = moments[..., 3]
    moment_vp_mu = moments[..., 4]
    abs_factor = arrays["abs_b"][None, None, :]
    curl_factor = arrays["prefac_bps"][None, :, None] * arrays["curl_normb_y"][None, None, :]
    density_like = abs_factor * moment_0 + curl_factor * moment_vp
    parallel_like = abs_factor * moment_vp + curl_factor * moment_vp2
    magnetic_like = abs_factor * moment_mu + curl_factor * moment_vp_mu
    species_axis = (None, slice(None), None)
    co_qn = np.sum(arrays["prefac_co_qn"][species_axis] * density_like, axis=1) * (
        arrays["jacobian"] / (arrays["abs_b"] * arrays["abs_b"])
    )[None, :]
    b_qn = np.sum(arrays["charge"][species_axis] * density_like, axis=1)
    b_amps_law = np.sum(arrays["prefac_b_amp"][species_axis] * parallel_like, axis=1)
    b_bpar = np.sum(arrays["prefac_b_bpar"][species_axis] * magnetic_like, axis=1)
    b_qn = np.where(arrays["is_compute"][None, :] == 1.0, b_qn, 0.0)
    b_amps_law = np.where(arrays["is_compute"][None, :] == 1.0, b_amps_law, 0.0)
    from genejax_refactor.field_solver.inputs.types import MaxwellFieldInputs

    return MaxwellFieldInputs(co_qn=co_qn, b_qn=b_qn, b_amps_law=b_amps_law, b_bpar=b_bpar)
