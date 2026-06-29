from __future__ import annotations

import jax.numpy as jnp

from genejax_refactor.field_solver.inputs import MaxwellFieldInputs, OhmInputs
from genejax_refactor.model import StaticModel
from genejax_refactor.runtime import RuntimePlan
from genejax_refactor.state import DynamicState, FieldState
from genejax_refactor.timestep.source_injection import (
    ExternalStageSources,
    add_external_kinetic_source,
    add_external_maxwell_source,
    add_external_ohm_source,
    stage_sources_for_plan,
)


def test_stage_sources_for_plan_invokes_provider() -> None:
    state = DynamicState(
        time=0.0,
        step=0,
        distribution=jnp.zeros((2,)),
        fields=FieldState(),
    )

    def provider(context):
        assert context.stage_time == 0.25
        assert context.stage_index == 2
        assert not context.is_endpoint
        return ExternalStageSources(kinetic=jnp.ones((2,)))

    plan = RuntimePlan(StaticModel(), dt=0.5, stage_source_provider=provider)
    sources = stage_sources_for_plan(
        plan,
        base_state=state,
        stage_state=state,
        stage_time=0.25,
        stage_index=2,
    )

    assert jnp.allclose(sources.kinetic, jnp.ones((2,)))


def test_add_external_maxwell_source_adds_rhs_terms_only() -> None:
    base = MaxwellFieldInputs(
        co_qn=jnp.array([[2.0, 3.0]]),
        b_qn=jnp.array([[1.0, 2.0]]),
        b_amps_law=jnp.array([[3.0, 4.0]]),
        b_bpar=jnp.array([[5.0, 6.0]]),
    )
    source = MaxwellFieldInputs(
        co_qn=jnp.array([[100.0, 200.0]]),
        b_qn=jnp.array([[0.5, 0.25]]),
        b_amps_law=jnp.array([[1.5, 2.5]]),
        b_bpar=jnp.array([[3.5, 4.5]]),
    )

    out = add_external_maxwell_source(base, source)

    assert jnp.allclose(out.co_qn, base.co_qn)
    assert jnp.allclose(out.b_qn, jnp.array([[1.5, 2.25]]))
    assert jnp.allclose(out.b_amps_law, jnp.array([[4.5, 6.5]]))
    assert jnp.allclose(out.b_bpar, jnp.array([[8.5, 10.5]]))


def test_add_external_kinetic_source() -> None:
    derivative = add_external_kinetic_source(jnp.array([1.0, 2.0]), jnp.array([0.25, -0.5]))

    assert jnp.allclose(derivative, jnp.array([1.25, 1.5]))


def test_add_external_ohm_source_preserves_lambda_and_adds_rhs() -> None:
    base = OhmInputs(
        lambda_ohm=jnp.array([[2.0, 3.0]]),
        b_ohm=jnp.array([[1.0, 2.0]]),
    )
    source = OhmInputs(
        lambda_ohm=jnp.array([[100.0, 200.0]]),
        b_ohm=jnp.array([[0.5, -0.25]]),
    )

    out = add_external_ohm_source(base, source)

    assert jnp.allclose(out.lambda_ohm, base.lambda_ohm)
    assert jnp.allclose(out.b_ohm, jnp.array([[1.5, 1.75]]))
