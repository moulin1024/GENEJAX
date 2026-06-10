from __future__ import annotations

import numpy as np

from genejax_refactor.field_solver.equations import build_field_equation_caches
from genejax_refactor.field_solver.hierarchy import jaxify_hierarchy, make_static_from_levels
from genejax_refactor.field_solver.inputs import MaxwellFieldInputs
from genejax_refactor.field_solver.stage import GMGPolicy
from genejax_refactor.field_solver.validation.annulus_mms import (
    AnnulusMMSConfig,
    build_annulus_hierarchy,
    coefficient_values,
)
from genejax_refactor.kinetic import KineticTermInputs
from genejax_refactor.kinetic.terms.collision import CollisionPlan
from genejax_refactor.kinetic.terms.induction import InductionPlan
from genejax_refactor.kinetic.terms.static_vlasov import StaticVlasovPlan
from genejax_refactor.timestep.stage import KineticFieldStageInputs, evaluate_kinetic_field_stage


def test_kinetic_field_stage_runs_with_real_ohm_adapter_and_field_solver() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    config = AnnulusMMSConfig(n=32, levels=3)
    host_levels = build_annulus_hierarchy(config)
    levels = jaxify_hierarchy(tuple(host_levels), jnp)
    field_static = make_static_from_levels(levels, jnp, presweeps=4, postsweeps=4, coarsest_sweeps=20)
    jacobian = jnp.asarray(coefficient_values(host_levels[0], config), dtype=jnp.float64)
    not_in_target = jnp.ones_like(jacobian)
    field_caches = build_field_equation_caches(jacobian, not_in_target, field_static, rho_over_l=1.0)

    n_phi = 1
    n_species = 1
    n_points = int(field_static.field_solver_arrays["n_points"])
    n_vp = 4
    n_mu = 2
    distribution = jnp.ones((n_phi, n_species, n_points, n_vp, n_mu), dtype=jnp.float64)
    collision_target = distribution + 0.25
    collision_frequency = jnp.ones_like(distribution) * 0.5
    pre_dynamic_expected = collision_frequency * (collision_target - distribution)
    zero_field = jnp.zeros((n_phi, n_points), dtype=jnp.float64)

    outputs = evaluate_kinetic_field_stage(
        KineticFieldStageInputs(
            distribution=distribution,
            static_inputs=KineticTermInputs(
                distribution=distribution,
                static_arrays={
                    "vp": jnp.linspace(-1.0, 1.0, n_vp, dtype=jnp.float64),
                    "vp_advection": 0.0,
                },
            ),
            collision_inputs=KineticTermInputs(
                distribution=distribution,
                static_arrays={
                    "collision_target": collision_target,
                    "collision_frequency": collision_frequency,
                },
            ),
            induction_inputs=KineticTermInputs(
                distribution=distribution,
                static_arrays={"epar_coefficient": jnp.ones_like(distribution) * -0.125},
            ),
            field_inputs=MaxwellFieldInputs(
                co_qn=jnp.broadcast_to(jacobian, (n_phi, n_points)),
                b_qn=zero_field,
                b_amps_law=zero_field,
                b_bpar=zero_field,
            ),
            field_static=field_static,
            field_caches=field_caches,
            ohm_arrays={
                "lambda_prefactors": jnp.asarray([0.0], dtype=jnp.float64),
                "b_prefactors": jnp.asarray([1.0], dtype=jnp.float64),
                "prefac_bps": jnp.asarray([0.0], dtype=jnp.float64),
                "abs_b": jnp.ones((n_points,), dtype=jnp.float64),
                "curl_normb_y": jnp.zeros((n_points,), dtype=jnp.float64),
                "is_compute": jnp.ones((n_points,), dtype=jnp.float64),
                "not_in_target": jnp.ones((n_points,), dtype=jnp.float64),
                "vp": jnp.linspace(-1.0, 1.0, n_vp, dtype=jnp.float64),
                "vp_weights": jnp.ones((n_vp,), dtype=jnp.float64),
                "mu_weights": jnp.ones((n_mu,), dtype=jnp.float64),
            },
            field_policy=GMGPolicy(tol=1.0e-8, atol=1.0e-12, maxiter=80),
        ),
        static_plan=StaticVlasovPlan(include_vp_advection=True),
        collision_plan=CollisionPlan(),
        induction_plan=InductionPlan(),
    )

    assert outputs.fields.epar is not None
    assert outputs.fields.diagnostics.ohm is not None
    np.testing.assert_allclose(
        np.asarray(outputs.pre_dynamic.pre_dynamic),
        np.asarray(pre_dynamic_expected),
    )
    np.testing.assert_allclose(
        np.asarray(outputs.full.total),
        np.asarray(outputs.pre_dynamic.pre_dynamic + outputs.dynamic.dynamic),
    )
    assert np.all(np.isfinite(np.asarray(outputs.fields.epar)))
    assert np.all(np.asarray(outputs.fields.diagnostics.ohm.iterations) <= 80)
    assert outputs.diagnostics.pre_dynamic is outputs.pre_dynamic.diagnostics
    assert outputs.diagnostics.field_solve is outputs.fields.diagnostics
    assert outputs.diagnostics.dynamic is outputs.dynamic.diagnostics
    assert outputs.diagnostics.full is outputs.full.diagnostics
