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
from genejax_refactor.kinetic.terms.collision import CollisionPlan
from genejax_refactor.kinetic.terms.induction import InductionPlan
from genejax_refactor.kinetic.terms.static_vlasov import StaticVlasovPlan
from genejax_refactor.model import StageContext, StaticModel
from genejax_refactor.state import DynamicState
from genejax_refactor.timestep.rk import step_kinetic_field_rk
from genejax_refactor.timestep.stage import evaluate_kinetic_field_stage
from genejax_refactor.timestep.stage_inputs import (
    StageInputOverlays,
    build_kinetic_field_stage_inputs,
)


def test_rk4_runs_real_kinetic_field_stage_smoke() -> None:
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
    vp = jnp.linspace(-1.0, 1.0, n_vp, dtype=jnp.float64)
    y0 = DynamicState(
        time=0.0,
        step=0,
        distribution=jnp.ones((n_phi, n_species, n_points, n_vp, n_mu), dtype=jnp.float64),
    )
    zero_field = jnp.zeros((n_phi, n_points), dtype=jnp.float64)
    static_model = StaticModel(
        kinetic_static_arrays={
            "static": {
                "vp": vp,
                "vp_advection": 0.0,
            },
            "induction": {
                "epar_coefficient": jnp.ones_like(y0.distribution) * -0.125,
            },
        },
        ohm_arrays={
            "lambda_prefactors": jnp.asarray([0.0], dtype=jnp.float64),
            "b_prefactors": jnp.asarray([1.0], dtype=jnp.float64),
            "prefac_bps": jnp.asarray([0.0], dtype=jnp.float64),
            "abs_b": jnp.ones((n_points,), dtype=jnp.float64),
            "curl_normb_y": jnp.zeros((n_points,), dtype=jnp.float64),
            "is_compute": jnp.ones((n_points,), dtype=jnp.float64),
            "not_in_target": jnp.ones((n_points,), dtype=jnp.float64),
            "vp": vp,
            "vp_weights": jnp.ones((n_vp,), dtype=jnp.float64),
            "mu_weights": jnp.ones((n_mu,), dtype=jnp.float64),
        },
        field_inputs_static=MaxwellFieldInputs(
            co_qn=jnp.broadcast_to(jacobian, (n_phi, n_points)),
            b_qn=zero_field,
            b_amps_law=zero_field,
            b_bpar=zero_field,
        ),
        field_static=field_static,
        field_caches=field_caches,
        policies={"field": GMGPolicy(tol=1.0e-8, atol=1.0e-12, maxiter=80)},
    )
    stage_indices = []
    stage_outputs = []

    def stage_input_builder(t, state: DynamicState, args, *, stage_index: int):
        stage_indices.append(stage_index)
        return build_kinetic_field_stage_inputs(
            StageContext(
                static_model=static_model,
                state=state,
                stage_time=float(t),
                stage_index=stage_index,
                args=args,
            ),
            overlays=StageInputOverlays(
                static_arrays={
                    "collision": {
                        "collision_target": state.distribution + 0.25,
                        "collision_frequency": jnp.ones_like(state.distribution) * 0.5,
                    }
                }
            ),
        )

    def stage_evaluator(stage_inputs):
        outputs = evaluate_kinetic_field_stage(
            stage_inputs,
            static_plan=StaticVlasovPlan(include_vp_advection=True),
            collision_plan=CollisionPlan(),
            induction_plan=InductionPlan(),
        )
        stage_outputs.append(outputs)
        return outputs

    def state_update(state: DynamicState, derivative, scale, time):
        return DynamicState(
            time=float(time),
            step=state.step,
            distribution=state.distribution + scale * derivative,
            fields=state.fields,
            axes=state.axes,
        )

    dt = 0.05
    result = step_kinetic_field_rk(
        y0,
        t0=0.0,
        dt=dt,
        state_update=state_update,
        stage_input_builder=stage_input_builder,
        stage_evaluator=stage_evaluator,
    )

    assert stage_indices == [1, 2, 3, 4]
    assert len(stage_outputs) == 4
    first_derivative = stage_outputs[0].full.total
    for outputs in stage_outputs:
        np.testing.assert_allclose(np.asarray(outputs.full.total), np.asarray(first_derivative))
        assert outputs.fields.epar is not None
        assert outputs.fields.diagnostics.ohm is not None
        assert np.all(np.asarray(outputs.fields.diagnostics.ohm.iterations) <= 80)
    np.testing.assert_allclose(
        np.asarray(result.state.distribution),
        np.asarray(y0.distribution + dt * first_derivative),
        rtol=1.0e-10,
        atol=1.0e-10,
    )
    np.testing.assert_allclose(np.asarray(result.derivative), np.asarray(first_derivative))
    assert len(result.stage_diagnostics) == 4
    assert result.stage_diagnostics[0].field_solve is stage_outputs[0].fields.diagnostics
