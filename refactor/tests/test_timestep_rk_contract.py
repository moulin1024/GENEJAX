from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from genejax_refactor.numerics.time_integration import (
    RK4_3_8_STEPPER,
    ButcherTableau,
    ExplicitRungeKutta,
)
from genejax_refactor.timestep.rk import build_stage_term, step_kinetic_field_rk


def test_build_stage_term_uses_full_total_as_derivative() -> None:
    calls = []

    def stage_input_builder(t, state, args, *, stage_index):
        calls.append(("input", t, state, args, stage_index))
        return SimpleNamespace(t=t, state=state, args=args, stage_index=stage_index)

    def stage_evaluator(stage_inputs):
        calls.append(("stage", stage_inputs.stage_index))
        return SimpleNamespace(
            full=SimpleNamespace(total=10.0 + stage_inputs.stage_index),
            diagnostics={"stage": stage_inputs.stage_index},
        )

    term = build_stage_term(
        stage_input_builder=stage_input_builder,
        stage_evaluator=stage_evaluator,
    )
    derivative, diagnostics = term(1.5, 2.0, {"token": "args"}, stage_index=3)

    assert derivative == 13.0
    assert diagnostics == {"stage": 3}
    assert calls == [
        ("input", 1.5, 2.0, {"token": "args"}, 3),
        ("stage", 3),
    ]


def test_step_kinetic_field_rk_delegates_stage_calls_and_state_update() -> None:
    stage_calls = []
    update_calls = []

    def stage_input_builder(t, state, args, *, stage_index):
        stage_calls.append((stage_index, float(t), float(state), args["scale"]))
        return SimpleNamespace(t=t, state=state, args=args, stage_index=stage_index)

    def stage_evaluator(stage_inputs):
        derivative = stage_inputs.args["scale"] * stage_inputs.stage_index
        return SimpleNamespace(
            full=SimpleNamespace(total=derivative),
            diagnostics=SimpleNamespace(stage_index=stage_inputs.stage_index),
        )

    def state_update(state, derivative, scale, time):
        update_calls.append((float(state), float(derivative), float(scale), float(time)))
        return state + scale * derivative

    stepper = ExplicitRungeKutta(
        tableau=ButcherTableau(
            nodes=(0.0, 1.0),
            weights=(0.25, 0.75),
        )
    )
    result = step_kinetic_field_rk(
        1.0,
        t0=2.0,
        dt=0.5,
        args={"scale": 2.0},
        state_update=state_update,
        stage_input_builder=stage_input_builder,
        stage_evaluator=stage_evaluator,
        stepper=stepper,
    )

    assert stage_calls == [
        (1, 2.0, 1.0, 2.0),
        (2, 2.5, 2.0, 2.0),
    ]
    assert update_calls == [
        (1.0, 2.0, 0.125, 2.0),
        (1.0, 2.0, 0.5, 2.5),
        (1.25, 4.0, 0.375, 2.0),
    ]
    assert result.state == 2.75
    assert result.derivative == 4.0
    assert [diag.stage_index for diag in result.stage_diagnostics] == [1, 2]


def test_step_kinetic_field_rk_uses_four_classical_stages_by_default() -> None:
    stage_indices = []

    def stage_input_builder(t, state, args, *, stage_index):
        stage_indices.append(stage_index)
        return SimpleNamespace(stage_index=stage_index)

    def stage_evaluator(stage_inputs):
        return SimpleNamespace(
            full=SimpleNamespace(total=np.asarray(1.0)),
            diagnostics=stage_inputs.stage_index,
        )

    def state_update(state, derivative, scale, time):
        return state + scale * derivative

    result = step_kinetic_field_rk(
        np.asarray(0.0),
        t0=0.0,
        dt=1.0,
        state_update=state_update,
        stage_input_builder=stage_input_builder,
        stage_evaluator=stage_evaluator,
    )

    assert stage_indices == [1, 2, 3, 4]
    np.testing.assert_allclose(result.state, 1.0)
    assert result.stage_diagnostics == (1, 2, 3, 4)


def test_three_eighths_rk4_uses_full_stage_coefficients() -> None:
    stage_states = []

    def stage_input_builder(t, state, args, *, stage_index):
        stage_states.append((stage_index, float(t), float(state)))
        return SimpleNamespace(stage_index=stage_index)

    def stage_evaluator(stage_inputs):
        return SimpleNamespace(
            full=SimpleNamespace(total=float(stage_inputs.stage_index)),
            diagnostics=stage_inputs.stage_index,
        )

    def state_update(state, derivative, scale, time):
        return state + scale * derivative

    result = step_kinetic_field_rk(
        10.0,
        t0=2.0,
        dt=0.3,
        state_update=state_update,
        stage_input_builder=stage_input_builder,
        stage_evaluator=stage_evaluator,
        stepper=RK4_3_8_STEPPER,
    )

    assert [item[0] for item in stage_states] == [1, 2, 3, 4]
    np.testing.assert_allclose(
        np.asarray([(time, state) for _, time, state in stage_states]),
        np.asarray(
            [
                (2.0, 10.0),
                (2.1, 10.1),
                (2.2, 10.5),
                (2.3, 10.6),
            ]
        ),
    )
    np.testing.assert_allclose(result.state, 10.75)
    assert result.stage_diagnostics == (1, 2, 3, 4)
