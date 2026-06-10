from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from genejax_refactor.model import StaticModel
from genejax_refactor.runtime import RuntimePlan, run_one_step
from genejax_refactor.state import DynamicState
from genejax_refactor.timestep.rk import step_kinetic_field_rk


def test_runtime_step_can_invoke_rk4_step_function() -> None:
    stage_calls = []
    state = DynamicState(
        time=2.0,
        step=9,
        distribution=np.asarray([1.0, 2.0, 3.0]),
    )
    plan = RuntimePlan(static_model=StaticModel(), dt=0.25)

    def step_function(plan_arg: RuntimePlan, state_arg: DynamicState):
        stepper_kwargs = {}
        if plan_arg.stepper is not None:
            stepper_kwargs["stepper"] = plan_arg.stepper
        rk_result = step_kinetic_field_rk(
            state_arg,
            t0=state_arg.time,
            dt=plan_arg.dt,
            args=plan_arg,
            state_update=state_update,
            stage_input_builder=stage_input_builder,
            stage_evaluator=stage_evaluator,
            **stepper_kwargs,
        )
        return SimpleNamespace(
            state=replace(
                rk_result.state,
                time=state_arg.time + plan_arg.dt,
                step=state_arg.step + 1,
            ),
            stage_diagnostics=rk_result.stage_diagnostics,
        )

    def stage_input_builder(t, stage_state: DynamicState, args, *, stage_index: int):
        stage_calls.append((stage_index, float(t), np.asarray(stage_state.distribution).copy()))
        return SimpleNamespace(stage_index=stage_index, time=t)

    def stage_evaluator(stage_inputs):
        return SimpleNamespace(
            full=SimpleNamespace(total=np.asarray([0.5, -0.25, 1.0])),
            diagnostics={"stage_index": stage_inputs.stage_index},
        )

    def state_update(stage_state: DynamicState, derivative, scale, time):
        return replace(
            stage_state,
            distribution=stage_state.distribution + scale * derivative,
        )

    result = run_one_step(plan, state, step_function=step_function)

    expected_derivative = np.asarray([0.5, -0.25, 1.0])
    np.testing.assert_allclose(
        result.state.distribution,
        state.distribution + plan.dt * expected_derivative,
    )
    assert result.state.time == 2.25
    assert result.state.step == 10
    assert [call[0] for call in stage_calls] == [1, 2, 3, 4]
    assert [event.name for event in result.events] == ["step_started", "step_finished"]
    assert result.events[0].step == 9
    assert result.events[1].step == 10
    assert result.diagnostics == (
        {"stage_index": 1},
        {"stage_index": 2},
        {"stage_index": 3},
        {"stage_index": 4},
    )
