from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from genejax_refactor.model import StaticModel
from genejax_refactor.runtime import RuntimePlan
from genejax_refactor.state import DynamicState, FieldState
from genejax_refactor.timestep import direct_runner, sectioned_runner
from genejax_refactor.timestep.sectioned_runner import SectionedRk4Runner


def test_direct_runner_final_field_solve_keeps_fields_on_device(monkeypatch) -> None:
    materialize_values = []
    zeros = np.zeros((1, 2), dtype=np.float64)

    def fake_solve_fields_for_state(_static_model, state, *, initial_guess=None, materialize=True):
        del initial_guess
        materialize_values.append(materialize)
        return state

    def fake_evaluate_direct_stage(_plan, stage_state, *, stage_time, stage_index, field_guess):
        del stage_time, stage_index, field_guess
        return SimpleNamespace(
            full=SimpleNamespace(total=np.ones_like(stage_state.distribution)),
            fields=SimpleNamespace(phi=zeros, apar=zeros, bpar=zeros, epar=zeros),
            diagnostics=None,
        )

    monkeypatch.setattr(direct_runner, "solve_fields_for_state", fake_solve_fields_for_state)
    monkeypatch.setattr(direct_runner, "evaluate_direct_stage", fake_evaluate_direct_stage)

    state = DynamicState(
        time=0.0,
        step=0,
        distribution=np.zeros((1, 1, 2, 1, 1), dtype=np.float64),
        fields=FieldState(phi=zeros, apar=zeros, bpar=zeros, epar=zeros),
    )
    plan = RuntimePlan(StaticModel(policies={"field": {"solver": "direct"}}), dt=0.25)

    result = direct_runner.step_direct_case(plan, state)

    assert materialize_values == [False, False, False, False]
    assert result.derivative is None


def test_sectioned_runner_final_field_solve_keeps_fields_on_device(monkeypatch) -> None:
    materialize_values = []
    zeros = np.zeros((1, 2), dtype=np.float64)

    def fake_solve_fields_for_state(_static_model, state, *, initial_guess=None, materialize=True):
        del initial_guess
        materialize_values.append(materialize)
        return state

    monkeypatch.setattr(sectioned_runner, "solve_fields_for_state", fake_solve_fields_for_state)

    runner = object.__new__(SectionedRk4Runner)
    runner.static_model = StaticModel()
    runner.field_inputs_kernel = lambda _distribution: (None, None, None, None)
    runner.field_solver = lambda *_args, **_kwargs: SimpleNamespace(
        phi=zeros,
        apar=zeros,
        bpar=zeros,
        diagnostics=SimpleNamespace(quasineutrality=None, ampere=None, placement=None),
    )
    runner.pre_dynamic_kernel = lambda *_args: np.ones((1, 1, 2, 1, 1), dtype=np.float64)
    runner.dynamic_kernel = lambda *_args: np.ones((1, 1, 2, 1, 1), dtype=np.float64)
    runner.rhs_combine_kernel = lambda pre_dynamic_rhs, dynamic_rhs: pre_dynamic_rhs + dynamic_rhs
    runner.state_update_kernel = lambda distribution, derivative, scale: distribution + scale * derivative
    runner.stage_update_kernel = runner.state_update_kernel
    runner.accumulated_update_kernel = runner.state_update_kernel
    runner.ohm_input_runner = lambda *_args: None
    runner.ohm_solver = lambda *_args, **_kwargs: (zeros, None)
    runner._stage_diagnostics = lambda *_args: None

    state = DynamicState(
        time=0.0,
        step=0,
        distribution=np.zeros((1, 1, 2, 1, 1), dtype=np.float64),
        fields=FieldState(phi=zeros, apar=zeros, bpar=zeros, epar=zeros),
    )
    plan = RuntimePlan(StaticModel(), dt=0.25)

    result = runner.step(plan, state)

    assert materialize_values == [False]
    assert result.derivative is None
