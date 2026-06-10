"""Runge-Kutta orchestration for kinetic-field stage evaluators."""

from __future__ import annotations

from collections.abc import Callable

from genejax_refactor.numerics.time_integration import CLASSICAL_RK4_STEPPER, ExplicitRungeKutta


def build_stage_term(
    *,
    stage_input_builder: Callable,
    stage_evaluator: Callable,
):
    """Adapt a stage evaluator to the Diffrax-like RK term shape."""

    def term(t, state, args, *, stage_index: int):
        stage_inputs = stage_input_builder(t, state, args, stage_index=stage_index)
        stage_outputs = stage_evaluator(stage_inputs)
        return stage_outputs.full.total, stage_outputs.diagnostics

    return term


def step_kinetic_field_rk(
    state,
    *,
    t0,
    dt,
    state_update: Callable,
    stage_input_builder: Callable,
    stage_evaluator: Callable,
    args=None,
    stepper: ExplicitRungeKutta = CLASSICAL_RK4_STEPPER,
):
    """Advance one RK step using an injected kinetic-field stage evaluator."""

    return stepper.step(
        build_stage_term(
            stage_input_builder=stage_input_builder,
            stage_evaluator=stage_evaluator,
        ),
        state,
        t0=t0,
        dt=dt,
        args=args,
        state_update=state_update,
    )
