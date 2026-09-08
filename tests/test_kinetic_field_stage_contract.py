from __future__ import annotations

from types import SimpleNamespace


from genejax.kinetic import KineticTermInputs
from genejax.timestep.stage import (
    KineticFieldStageInputs,
    evaluate_kinetic_field_stage,
)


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
