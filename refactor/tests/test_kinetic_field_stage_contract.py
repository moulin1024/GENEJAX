from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from genejax_refactor.field_solver import FieldSolverPlacement
from genejax_refactor.kinetic import KineticTermInputs
from genejax_refactor.kinetic.terms.collision import CollisionPlan
from genejax_refactor.kinetic.terms.induction import InductionPlan
from genejax_refactor.kinetic.terms.static_vlasov import StaticVlasovPlan
from genejax_refactor.sharding import CommunicationPlan, requires_halo
from genejax_refactor.timestep.stage import (
    KineticFieldStageDiagnostics,
    KineticFieldStageInputs,
    evaluate_kinetic_field_stage,
)


def test_kinetic_field_stage_evaluates_pre_dynamic_field_dynamic_total() -> None:
    import jax.numpy as jnp

    distribution = jnp.arange(2 * 1 * 2 * 4 * 1, dtype=jnp.float32).reshape((2, 1, 2, 4, 1))
    epar = jnp.ones((2, 2), dtype=jnp.float32) * 0.75
    static_inputs = KineticTermInputs(
        distribution=distribution,
        static_arrays={
            "vp": jnp.linspace(-1.0, 1.0, 4),
            "vp_advection": 0.25,
        },
    )
    collision_inputs = KineticTermInputs(
        distribution=distribution,
        static_arrays={
            "target": jnp.ones_like(distribution) * 2.0,
            "nu": jnp.ones_like(distribution) * 0.5,
        },
    )
    induction_inputs = KineticTermInputs(
        distribution=distribution,
        static_arrays={"epar_coefficient": jnp.ones_like(distribution) * -0.25},
    )
    records = {}

    def fake_ohm_builder(distribution_arg, pre_dynamic, arrays):
        assert distribution_arg is distribution
        assert arrays["token"] == "ohm-arrays"
        records["pre_dynamic"] = pre_dynamic
        return SimpleNamespace(name="ohm-inputs")

    expected_placement = FieldSolverPlacement(mode="delegated", device_role="field_solver")

    def fake_field_solver(
        field_inputs,
        static,
        caches,
        *,
        ohm_inputs,
        policy,
        initial_guess,
        placement: FieldSolverPlacement | None,
    ):
        assert field_inputs == "field-inputs"
        assert static == "field-static"
        assert caches == "field-caches"
        assert ohm_inputs.name == "ohm-inputs"
        assert policy == "policy"
        assert initial_guess == "guess"
        assert placement is expected_placement
        return SimpleNamespace(epar=epar, diagnostics="field-diag")

    outputs = evaluate_kinetic_field_stage(
        KineticFieldStageInputs(
            distribution=distribution,
            static_inputs=static_inputs,
            collision_inputs=collision_inputs,
            induction_inputs=induction_inputs,
            field_inputs="field-inputs",
            field_static="field-static",
            field_caches="field-caches",
            ohm_arrays={"token": "ohm-arrays"},
            field_policy="policy",
            field_initial_guess="guess",
            field_solver_placement=expected_placement,
            communication_plan=CommunicationPlan((requires_halo("phi", 1),)),
        ),
        static_plan=StaticVlasovPlan(include_vp_advection=True),
        collision_plan=CollisionPlan(target_name="target", frequency_name="nu"),
        induction_plan=InductionPlan(),
        ohm_builder=fake_ohm_builder,
        field_solver=fake_field_solver,
    )

    expected_dynamic = jnp.ones_like(distribution) * (-0.25 * epar[:, None, :, None, None])
    np.testing.assert_allclose(np.asarray(outputs.dynamic.dynamic), np.asarray(expected_dynamic))
    np.testing.assert_allclose(
        np.asarray(outputs.full.total),
        np.asarray(outputs.pre_dynamic.pre_dynamic + outputs.dynamic.dynamic),
    )
    assert outputs.pre_dynamic is records["pre_dynamic"]
    assert outputs.ohm_inputs.name == "ohm-inputs"
    assert outputs.fields.diagnostics == "field-diag"
    assert isinstance(outputs.diagnostics, KineticFieldStageDiagnostics)
    assert outputs.diagnostics.pre_dynamic is outputs.pre_dynamic.diagnostics
    assert outputs.diagnostics.field_solve == "field-diag"
    assert outputs.diagnostics.dynamic is outputs.dynamic.diagnostics
    assert outputs.diagnostics.full is outputs.full.diagnostics
    assert outputs.diagnostics.communication_plan == CommunicationPlan((requires_halo("phi", 1),))
    assert outputs.full.diagnostics.dynamic.induction.subterms.names == ("epar",)
    assert "epar" not in induction_inputs.fields


def test_kinetic_field_stage_requires_epar_from_field_solve() -> None:
    import jax.numpy as jnp
    import pytest

    distribution = jnp.ones((1, 1, 1, 4, 1))
    inputs = KineticFieldStageInputs(
        distribution=distribution,
        static_inputs=KineticTermInputs(
            distribution=distribution,
            static_arrays={"vp": jnp.linspace(-1.0, 1.0, 4), "vp_advection": 0.0},
        ),
        collision_inputs=KineticTermInputs(
            distribution=distribution,
            static_arrays={"collision_target": distribution, "collision_frequency": 0.0},
        ),
        induction_inputs=KineticTermInputs(
            distribution=distribution,
            static_arrays={"epar_coefficient": jnp.ones_like(distribution)},
        ),
        field_inputs=None,
        field_static=None,
        field_caches=None,
    )

    def fake_ohm_builder(distribution_arg, pre_dynamic, arrays):
        return SimpleNamespace()

    def fake_field_solver(*args, **kwargs):
        return SimpleNamespace(epar=None, diagnostics=None)

    with pytest.raises(ValueError, match="epar"):
        evaluate_kinetic_field_stage(
            inputs,
            ohm_builder=fake_ohm_builder,
            field_solver=fake_field_solver,
        )
