from __future__ import annotations

import numpy as np

from genejax_refactor.field_solver.equations import (
    assemble_ampere_request,
    assemble_ohm_request,
    assemble_quasineutrality_request,
    build_field_equation_caches,
)
from genejax_refactor.field_solver.hierarchy import jaxify_hierarchy, make_static_from_levels
from genejax_refactor.field_solver.inputs import MaxwellFieldInputs, OhmInputs
from genejax_refactor.field_solver.operators import field_matvec_batched
from genejax_refactor.field_solver.stage import (
    FieldInitialGuess,
    FieldSolverPlacement,
    GMGPolicy,
    build_jitted_gmg_field_stage_runner,
    build_jitted_gmg_ohm_solve_runner,
    solve_field_stage,
)
from genejax_refactor.field_solver.validation.annulus_mms import (
    AnnulusMMSConfig,
    build_annulus_hierarchy,
    coefficient_values,
)


def test_field_stage_solves_maxwell_and_ohm_requests() -> None:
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

    base = jnp.sin(jnp.linspace(0.0, 3.0, n_points, dtype=jnp.float64))
    base = base.at[boundary0].set(0.0)
    exact = jnp.stack([base, 1.125 * base], axis=0)
    zero_source = jnp.zeros((n_points,), dtype=jnp.float64)
    lambda_zero = jnp.zeros((n_points,), dtype=jnp.float64)

    qn_template = assemble_quasineutrality_request(jacobian, zero_source, static, caches)
    amp_template = assemble_ampere_request(zero_source, static, caches)
    ohm_template = assemble_ohm_request(lambda_zero, zero_source, static, caches)
    qn_rhs = field_matvec_batched(
        jnp.broadcast_to(qn_template.coeffs, exact.shape[:1] + qn_template.coeffs.shape),
        exact,
        static,
    )
    amp_rhs = field_matvec_batched(
        jnp.broadcast_to(amp_template.coeffs, exact.shape[:1] + amp_template.coeffs.shape),
        exact,
        static,
    )
    ohm_rhs = field_matvec_batched(
        _broadcast_operator(ohm_template.coeffs, exact.shape[:1], jnp),
        exact,
        static,
    )

    field_inputs = MaxwellFieldInputs(
        co_qn=jnp.broadcast_to(jacobian, exact.shape),
        b_qn=qn_rhs,
        b_amps_law=amp_rhs,
        b_bpar=2.0 * exact,
    )
    ohm_inputs = OhmInputs(
        lambda_ohm=jnp.zeros_like(exact),
        b_ohm=ohm_rhs,
    )
    policy = GMGPolicy(tol=1.0e-8, atol=1.0e-12, maxiter=80)
    outputs = solve_field_stage(
        field_inputs,
        static,
        caches,
        ohm_inputs=ohm_inputs,
        policy=policy,
    )

    inner0 = np.asarray(static.field_solver_arrays["inner0"])
    np.testing.assert_allclose(np.asarray(outputs.phi[:, inner0]), np.asarray(exact[:, inner0]), rtol=1.0e-6, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(outputs.apar[:, inner0]), np.asarray(exact[:, inner0]), rtol=1.0e-6, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(outputs.epar[:, inner0]), np.asarray(exact[:, inner0]), rtol=1.0e-6, atol=1.0e-6)
    np.testing.assert_allclose(np.asarray(outputs.bpar), np.asarray(2.0 * exact), rtol=0.0, atol=0.0)
    assert np.all(np.asarray(outputs.diagnostics.quasineutrality.iterations) <= 80)
    assert np.all(np.asarray(outputs.diagnostics.ampere.iterations) <= 80)
    assert outputs.diagnostics.ohm is not None
    assert np.all(np.asarray(outputs.diagnostics.ohm.iterations) <= 80)
    assert outputs.diagnostics.placement == FieldSolverPlacement()

    runner = build_jitted_gmg_field_stage_runner(static, caches, policy)
    jitted_outputs = runner(
        field_inputs,
        static,
        caches,
        ohm_inputs=ohm_inputs,
        initial_guess=FieldInitialGuess(
            phi=0.5 * exact,
            apar=0.5 * exact,
            epar=0.5 * exact,
        ),
    )
    np.testing.assert_allclose(
        np.asarray(jitted_outputs.phi[:, inner0]),
        np.asarray(exact[:, inner0]),
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(jitted_outputs.apar[:, inner0]),
        np.asarray(exact[:, inner0]),
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(jitted_outputs.epar[:, inner0]),
        np.asarray(exact[:, inner0]),
        rtol=1.0e-6,
        atol=1.0e-6,
    )


def test_ohm_runner_smoke() -> None:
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
    inner0 = np.asarray(static.field_solver_arrays["inner0"])

    base = jnp.sin(jnp.linspace(0.0, 3.0, n_points, dtype=jnp.float64))
    base = base.at[boundary0].set(0.0)
    exact = jnp.stack([base, 1.125 * base], axis=0)
    zero_source = jnp.zeros((n_points,), dtype=jnp.float64)
    lambda_zero = jnp.zeros((n_points,), dtype=jnp.float64)
    ohm_template = assemble_ohm_request(lambda_zero, zero_source, static, caches)
    ohm_rhs = field_matvec_batched(
        _broadcast_operator(ohm_template.coeffs, exact.shape[:1], jnp),
        exact,
        static,
    )

    runner = build_jitted_gmg_ohm_solve_runner(
        static,
        caches,
        GMGPolicy(tol=1.0e-8, atol=1.0e-12, maxiter=80),
    )
    epar, diagnostics = runner(
        OhmInputs(lambda_ohm=jnp.zeros_like(exact), b_ohm=ohm_rhs),
        initial_guess=0.5 * exact,
    )

    relative_error = np.linalg.norm(np.asarray(epar[:, inner0] - exact[:, inner0])) / np.linalg.norm(
        np.asarray(exact[:, inner0])
    )
    assert float(np.asarray(diagnostics.max_relative_residual)) < 1.0e-4
    assert relative_error < 1.0e-4


def _broadcast_operator(coeffs, batch_shape: tuple[int, ...], jnp):
    if isinstance(coeffs, dict):
        return {
            key: value if key.endswith("_base") else jnp.broadcast_to(value, batch_shape + value.shape)
            for key, value in coeffs.items()
        }
    return jnp.broadcast_to(coeffs, batch_shape + coeffs.shape)
