"""Direct and sectioned timestep runners for production run paths."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp

from genejax.field_solver.inputs import build_maxwell_field_inputs
from genejax.field_solver.runtime import (
    field_initial_guess_from_outputs,
    field_initial_guess_from_state,
    field_solver_for_model,
    solve_fields_for_state,
)
from genejax.model import StageContext
from genejax.numerics.time_integration import StepResult
from genejax.runtime import RuntimePlan
from genejax.state import DynamicState
from genejax.timestep.schedule import run_rk4_schedule
from genejax.timestep.stage import evaluate_kinetic_field_stage
from genejax.timestep.stage_inputs import (
    StageInputOverlays,
    build_kinetic_field_stage_inputs,
)


def step_direct_case(plan: RuntimePlan, state: DynamicState) -> StepResult:
    """Advance one global state with the selected single-layout timestep runner."""

    static_model = plan.static_model
    if static_model.policies["field"].get("solver") == "hypre":
        if plan.stepper is None:
            raise RuntimeError("HYPRE stepping requires a prepared stepper on RuntimePlan")
        return plan.stepper.step(plan, state)

    def solve(stage_state, guess):
        return solve_fields_for_state(
            static_model, stage_state, initial_guess=guess, materialize=False,
            field_solver=plan.resources.field_solver if plan.resources else None,
        )

    def evaluate(distribution, time, index, guess):
        stage_state = state if index == 1 else solve(
            replace(state, distribution=distribution, time=time), guess,
        )
        outputs = evaluate_direct_stage(
            plan, stage_state, stage_time=time, stage_index=index, field_guess=guess,
        )
        return outputs.full.total, field_initial_guess_from_outputs(outputs.fields), outputs.diagnostics

    def update(distribution, derivative, scale, index, kind):
        return (jnp.asarray(distribution, dtype=jnp.float64)
                + jnp.asarray(scale, dtype=jnp.float64) * jnp.asarray(derivative, dtype=jnp.float64))

    return run_rk4_schedule(
        state, plan.dt, initial_guess=field_initial_guess_from_state(state),
        evaluate=evaluate, update=update, finish=solve,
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
        field_solver=(plan.resources.field_solver if plan.resources else field_solver_for_model(static_model)),
    )


def state_update(state: DynamicState, derivative, scale: float, time: float) -> DynamicState:
    """Apply one RK weighted derivative update."""

    return replace(
        state,
        time=float(time),
        distribution=jnp.asarray(state.distribution, dtype=jnp.float64)
        + jnp.asarray(scale, dtype=jnp.float64) * jnp.asarray(derivative, dtype=jnp.float64),
    )
