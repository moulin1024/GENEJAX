from __future__ import annotations

import numpy as np

from genejax_refactor.field_solver.equations import (
    assemble_ampere_request,
    assemble_field_operator_hierarchy_from_components,
    assemble_ohm_request,
    assemble_quasineutrality_request,
    build_field_equation_caches,
    host_field_xi_lambda,
    host_ohm_xi,
    restrict_field_inner_levels,
)
from genejax_refactor.field_solver.hierarchy import jaxify_hierarchy, make_static_from_levels
from genejax_refactor.field_solver.operators import materialize_operator_coeffs
from genejax_refactor.field_solver.validation.annulus_mms import (
    AnnulusMMSConfig,
    build_annulus_hierarchy,
    coefficient_values,
)


def test_field_equation_adapters_build_solver_requests() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    config = AnnulusMMSConfig(n=32, levels=3)
    host_levels = build_annulus_hierarchy(config)
    levels = jaxify_hierarchy(tuple(host_levels), jnp)
    static = make_static_from_levels(levels, jnp)
    jacobian_host = coefficient_values(host_levels[0], config)
    not_in_target_host = np.ones_like(jacobian_host)
    not_in_target_host[np.asarray(host_levels[0]["inner0"], dtype=np.int32)[::7]] = 0.0
    rho_over_l = 0.37

    qn_xi_host, qn_lambda_host = host_field_xi_lambda(
        jacobian_host,
        not_in_target_host,
        tuple(host_levels),
        equation="quasineutrality",
        rho_over_l=rho_over_l,
    )
    amp_xi_host, amp_lambda_host = host_field_xi_lambda(
        jacobian_host,
        not_in_target_host,
        tuple(host_levels),
        equation="ampere",
        rho_over_l=rho_over_l,
    )
    ohm_xi_host = host_ohm_xi(
        jacobian_host,
        not_in_target_host,
        tuple(host_levels),
        rho_over_l=rho_over_l,
    )

    caches = build_field_equation_caches(
        jnp.asarray(jacobian_host, dtype=jnp.float64),
        jnp.asarray(not_in_target_host, dtype=jnp.float64),
        static,
        rho_over_l=rho_over_l,
    )

    np.testing.assert_allclose(np.asarray(caches.quasineutrality["xi_levels"][0]), qn_xi_host)
    np.testing.assert_allclose(np.asarray(caches.quasineutrality["lambda_levels"][0]), qn_lambda_host)
    np.testing.assert_allclose(np.asarray(caches.ampere["levels"][0]["coeffs"][:, 4] > 0.0), np.ones_like(amp_xi_host, dtype=bool))
    np.testing.assert_allclose(
        np.asarray(caches.ohm["xi_levels"][0]),
        ohm_xi_host,
    )
    assert np.count_nonzero(amp_lambda_host) > 0

    source = jnp.zeros((int(static.field_solver_arrays["n_points"]),), dtype=jnp.float64)
    lambda_values = jnp.ones_like(source)
    qn_request = assemble_quasineutrality_request(
        jnp.asarray(jacobian_host, dtype=jnp.float64),
        source,
        static,
        caches,
    )
    amp_request = assemble_ampere_request(source, static, caches)
    ohm_request = assemble_ohm_request(lambda_values, source, static, caches)
    full_ohm_coeffs, _, full_ohm_diag, full_ohm_levels = assemble_field_operator_hierarchy_from_components(
        caches.ohm["co_levels"],
        caches.ohm["xi_levels"],
        restrict_field_inner_levels(lambda_values[static.field_solver_arrays["inner0"]], static),
        source,
        static,
    )

    assert qn_request.equation == "quasineutrality"
    assert amp_request.equation == "ampere"
    assert ohm_request.equation == "ohm"
    assert "base_levels" in caches.ohm
    assert len(qn_request.level_operators) == config.levels
    assert len(amp_request.level_operators) == config.levels
    assert len(ohm_request.level_operators) == config.levels
    assert qn_request.rhs.shape == source.shape
    assert amp_request.rhs.shape == source.shape
    assert ohm_request.rhs.shape == source.shape
    np.testing.assert_allclose(np.asarray(materialize_operator_coeffs(ohm_request.coeffs)), np.asarray(full_ohm_coeffs))
    np.testing.assert_allclose(np.asarray(ohm_request.diag), np.asarray(full_ohm_diag))
    for cached_level, full_level in zip(ohm_request.level_operators, full_ohm_levels, strict=True):
        np.testing.assert_allclose(np.asarray(materialize_operator_coeffs(cached_level)), np.asarray(full_level["coeffs"]))
        np.testing.assert_allclose(np.asarray(cached_level["diag"]), np.asarray(full_level["diag"]))
