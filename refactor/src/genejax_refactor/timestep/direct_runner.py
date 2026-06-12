"""Direct and sectioned timestep runners for production run paths."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp

from genejax_refactor.field_solver.inputs import build_maxwell_field_inputs
from genejax_refactor.field_solver.runtime import (
    field_initial_guess_from_outputs,
    field_initial_guess_from_state,
    field_solver_for_model,
    solve_fields_for_state,
)
from genejax_refactor.model import StageContext
from genejax_refactor.numerics.time_integration import CLASSICAL_RK4, StepResult
from genejax_refactor.runtime import RuntimePlan
from genejax_refactor.state import DynamicState
from genejax_refactor.timestep.sectioned_runner import sectioned_rk4_runner_for_plan
from genejax_refactor.timestep.stage import evaluate_kinetic_field_stage
from genejax_refactor.timestep.stage_inputs import (
    StageInputOverlays,
    build_kinetic_field_stage_inputs,
)


def step_direct_case(plan: RuntimePlan, state: DynamicState) -> StepResult:
    """Advance one global state with the selected single-layout timestep runner."""

    static_model = plan.static_model
    if static_model.policies["field"].get("solver") == "gmg":
        return sectioned_rk4_runner_for_plan(plan).step(plan, state)

    accumulated = state
    previous_derivative = None
    previous_field_guess = field_initial_guess_from_state(state)
    stage_diagnostics = []

    for stage_index, (node, weight) in enumerate(
        zip(CLASSICAL_RK4.nodes, CLASSICAL_RK4.weights, strict=True),
        start=1,
    ):
        stage_time = float(state.time + node * plan.dt)
        if stage_index == 1:
            stage_state = state
        else:
            if previous_derivative is None:
                raise RuntimeError("RK previous stage derivative is missing")
            stage_state = state_update(
                state,
                previous_derivative,
                node * plan.dt,
                stage_time,
            )
            stage_state = solve_fields_for_state(
                static_model,
                stage_state,
                initial_guess=previous_field_guess,
                materialize=False,
            )

        outputs = evaluate_direct_stage(
            plan,
            stage_state,
            stage_time=stage_time,
            stage_index=stage_index,
            field_guess=previous_field_guess,
        )
        derivative = outputs.full.total
        accumulated = state_update(
            accumulated,
            derivative,
            weight * plan.dt,
            state.time,
        )
        previous_derivative = derivative
        previous_field_guess = field_initial_guess_from_outputs(outputs.fields)
        stage_diagnostics.append(outputs.diagnostics)

    next_state = replace(
        accumulated,
        time=float(state.time + plan.dt),
        step=int(state.step + 1),
        fields=replace(accumulated.fields, epar=previous_field_guess.epar),
    )
    final_state = solve_fields_for_state(
        static_model,
        next_state,
        initial_guess=previous_field_guess,
        materialize=False,
    )
    return StepResult(
        state=final_state,
        derivative=None,
        stage_diagnostics=tuple(stage_diagnostics),
    )


def evaluate_direct_stage(
    plan: RuntimePlan,
    stage_state: DynamicState,
    *,
    stage_time: float,
    stage_index: int,
    field_guess,
):
    """Evaluate one global direct-solver RK stage."""

    static_model = plan.static_model
    context = StageContext(
        static_model=static_model,
        state=stage_state,
        stage_time=stage_time,
        stage_index=stage_index,
    )
    collision = dict(static_model.kinetic_static_arrays["collision"])
    collision["collision_target"] = jnp.asarray(stage_state.distribution, dtype=jnp.float64)
    if plan.cached_collision_logarithm is not None:
        collision["collision_collog"] = plan.cached_collision_logarithm
    inputs = build_kinetic_field_stage_inputs(
        context,
        overlays=StageInputOverlays(static_arrays={"collision": collision}),
    )
    field_inputs = build_maxwell_field_inputs(inputs.distribution, static_model.field_inputs_static)
    return evaluate_kinetic_field_stage(
        replace(
            inputs,
            field_inputs=field_inputs,
            field_initial_guess=field_guess,
        ),
        static_plan=static_model.plans["static_vlasov"],
        collision_plan=static_model.plans["collision"],
        induction_plan=static_model.plans["induction"],
        field_solver=field_solver_for_model(static_model),
    )


def state_update(state: DynamicState, derivative, scale: float, time: float) -> DynamicState:
    """Apply one RK weighted derivative update."""

    return replace(
        state,
        time=float(time),
        distribution=jnp.asarray(state.distribution, dtype=jnp.float64)
        + jnp.asarray(scale, dtype=jnp.float64) * jnp.asarray(derivative, dtype=jnp.float64),
    )
