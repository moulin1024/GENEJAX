from __future__ import annotations

import numpy as np

from genejax_refactor.field_solver.ohm import (
    build_ohm_inputs_from_distribution,
    build_ohm_inputs_from_kinetic_pre_dynamic,
)
from genejax_refactor.kinetic import KineticPreDynamicDiagnostics, KineticTermInputs
from genejax_refactor.kinetic.pre_dynamic import build_pre_dynamic_kinetic_rhs
from genejax_refactor.kinetic.terms.collision import CollisionPlan
from genejax_refactor.kinetic.terms.static_vlasov import StaticVlasovPlan


def test_typed_kinetic_pre_dynamic_feeds_ohm_inputs() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    distribution = (
        jnp.arange(2 * 2 * 3 * 5 * 4, dtype=jnp.float64).reshape((2, 2, 3, 5, 4)) * 1.0e-3
        + 0.5
    )
    static_inputs = KineticTermInputs(
        distribution=distribution,
        static_arrays={
            "vp": jnp.linspace(-1.0, 1.0, 5, dtype=jnp.float64),
            "vp_advection": jnp.asarray(0.125, dtype=jnp.float64),
        },
    )
    collision_inputs = KineticTermInputs(
        distribution=distribution,
        static_arrays={
            "target": jnp.ones_like(distribution) * 0.75,
            "nu": jnp.ones_like(distribution) * 0.05,
        },
    )
    pre_dynamic = build_pre_dynamic_kinetic_rhs(
        static_inputs,
        collision_inputs,
        static_plan=StaticVlasovPlan(include_vp_advection=True),
        collision_plan=CollisionPlan(target_name="target", frequency_name="nu"),
    )
    arrays = _ohm_arrays(jnp)

    from_adapter = build_ohm_inputs_from_kinetic_pre_dynamic(distribution, pre_dynamic, arrays)
    direct = build_ohm_inputs_from_distribution(distribution, pre_dynamic.pre_dynamic, arrays)

    np.testing.assert_allclose(np.asarray(from_adapter.lambda_ohm), np.asarray(direct.lambda_ohm))
    np.testing.assert_allclose(np.asarray(from_adapter.b_ohm), np.asarray(direct.b_ohm))
    assert isinstance(pre_dynamic.diagnostics, KineticPreDynamicDiagnostics)
    assert pre_dynamic.diagnostics.static.subterms.names == ("vp_advection",)
    assert pre_dynamic.diagnostics.collision.subterms.names == ("relaxation",)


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
