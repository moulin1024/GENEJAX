"""Direct and sectioned timestep runners for production run paths."""

from __future__ import annotations

from dataclasses import replace
import os

import jax.numpy as jnp

from genejax_refactor.field_solver.inputs import build_maxwell_field_inputs
from genejax_refactor.field_solver.runtime import (
    field_initial_guess_from_outputs,
    field_initial_guess_from_state,
    field_solver_for_model,
    solve_fields_for_state,
)
from genejax_refactor.model import StageContext
from genejax_refactor.numerics.time_integration import (
    CLASSICAL_RK4,
    RK4_3_8,
    ButcherTableau,
    StepResult,
)
from genejax_refactor.runtime import RuntimePlan
from genejax_refactor.state import DynamicState
from genejax_refactor.timestep.field_tolerance import estimate_field_tolerance_from_rhs
from genejax_refactor.timestep.sectioned_runner import sectioned_rk4_runner_for_plan
from genejax_refactor.timestep.source_injection import (
    add_external_kinetic_source_to_outputs,
    add_external_maxwell_source,
    add_external_ohm_source,
    stage_sources_for_plan,
)
from genejax_refactor.timestep.stage import evaluate_kinetic_field_stage
from genejax_refactor.timestep.stage_inputs import (
    StageInputOverlays,
    build_kinetic_field_stage_inputs,
)


def step_direct_case(plan: RuntimePlan, state: DynamicState) -> StepResult:
    """Advance one global state with the selected single-layout timestep runner."""

    static_model = plan.static_model
    if static_model.policies["field"].get("solver") == "gmg" or _sectioned_field_experiment_enabled():
        return sectioned_rk4_runner_for_plan(plan).step(plan, state)
    return _step_direct_tableau_case(plan, state, tableau=CLASSICAL_RK4)


def step_direct_3_8_case(plan: RuntimePlan, state: DynamicState) -> StepResult:
    """Advance one global state with the RK4 3/8-rule tableau."""

    static_model = plan.static_model
    if static_model.policies["field"].get("solver") == "gmg" or _sectioned_field_experiment_enabled():
        return sectioned_rk4_runner_for_plan(plan, tableau=RK4_3_8).step(plan, state)
    return _step_direct_tableau_case(plan, state, tableau=RK4_3_8)


def _sectioned_field_experiment_enabled() -> bool:
    return any(
        os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}
        for name in (
            "GENEJAX_EXPERIMENTAL_AMPERE_CHEB",
            "GENEJAX_EXPERIMENTAL_QN_GALERKIN",
            "GENEJAX_EXPERIMENTAL_OHM_GALERKIN",
        )
    )


def _skip_field_tolerance_estimate() -> bool:
    return os.environ.get("GENEJAX_SKIP_FIELD_TOLERANCE_ESTIMATE", "").strip().lower() in {"1", "true", "yes", "on"}


def _step_direct_tableau_case(plan: RuntimePlan, state: DynamicState, *, tableau: ButcherTableau) -> StepResult:
    """Advance one global direct-solver state with an explicit RK tableau."""

    static_model = plan.static_model
    accumulated = state
    derivatives = []
    previous_field_guess = field_initial_guess_from_state(state)
    stage_diagnostics = []

    for stage_index, (node, weight) in enumerate(
        zip(tableau.nodes, tableau.weights, strict=True),
        start=1,
    ):
        stage_time = float(state.time + node * plan.dt)
        if stage_index == 1:
            stage_state = state
        else:
            stage_state = stage_state_from_derivatives(
                state,
                derivatives,
                coefficients=tableau.stage_coefficients[stage_index - 1],
                dt=float(plan.dt),
                stage_time=stage_time,
            )
        stage_sources = stage_sources_for_plan(
            plan,
            base_state=state,
            stage_state=stage_state,
            stage_time=stage_time,
            stage_index=stage_index,
        )
        if stage_index != 1 or stage_sources.maxwell is not None:
            stage_state = _solve_fields_for_state_with_optional_source(
                static_model,
                stage_state,
                initial_guess=previous_field_guess,
                maxwell_source=stage_sources.maxwell,
                materialize=False,
            )

        evaluate_kwargs = {}
        if plan.stage_source_provider is not None:
            evaluate_kwargs["stage_sources"] = stage_sources
        outputs = evaluate_direct_stage(
            plan,
            stage_state,
            stage_time=stage_time,
            stage_index=stage_index,
            field_guess=previous_field_guess,
            **evaluate_kwargs,
        )
        derivative = outputs.full.total
        field_tolerance = (
            None
            if _skip_field_tolerance_estimate()
            else estimate_field_tolerance_from_rhs(
                derivative,
                derivatives[-1] if derivatives else None,
                stage_index=stage_index,
                dt=float(plan.dt),
            )
        )
        accumulated = state_update(
            accumulated,
            derivative,
            weight * plan.dt,
            state.time,
        )
        derivatives.append(derivative)
        previous_field_guess = field_initial_guess_from_outputs(outputs.fields)
        stage_diagnostics.append(
            None
            if outputs.diagnostics is None
            else replace(outputs.diagnostics, field_tolerance=field_tolerance)
        )

    next_state = replace(
        accumulated,
        time=float(state.time + plan.dt),
        step=int(state.step + 1),
        fields=replace(accumulated.fields, epar=previous_field_guess.epar),
    )
    endpoint_sources = stage_sources_for_plan(
        plan,
        base_state=state,
        stage_state=next_state,
        stage_time=float(state.time + plan.dt),
        stage_index=0,
        is_endpoint=True,
    )
    final_state = _solve_fields_for_state_with_optional_source(
        static_model,
        next_state,
        initial_guess=previous_field_guess,
        maxwell_source=endpoint_sources.maxwell,
        materialize=False,
    )
    return StepResult(
        state=final_state,
        derivative=None,
        stage_diagnostics=tuple(stage_diagnostics),
    )


def stage_state_from_derivatives(
    state: DynamicState,
    derivatives,
    *,
    coefficients: tuple[float, ...],
    dt: float,
    stage_time: float,
) -> DynamicState:
    """Build one explicit RK stage state from prior stage derivatives."""

    if len(coefficients) != len(derivatives):
        raise RuntimeError(
            f"RK stage coefficient count {len(coefficients)} does not match derivative count {len(derivatives)}"
        )
    distribution = jnp.asarray(state.distribution, dtype=jnp.float64)
    for derivative, coefficient in zip(derivatives, coefficients, strict=True):
        if coefficient != 0.0:
            distribution = distribution + jnp.asarray(coefficient * dt, dtype=jnp.float64) * jnp.asarray(
                derivative,
                dtype=jnp.float64,
            )
    return replace(
        state,
        time=float(stage_time),
        distribution=distribution,
    )


def evaluate_direct_stage(
    plan: RuntimePlan,
    stage_state: DynamicState,
    *,
    stage_time: float,
    stage_index: int,
    field_guess,
    stage_sources=None,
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
    field_inputs = add_external_maxwell_source(
        field_inputs,
        None if stage_sources is None else stage_sources.maxwell,
    )
    field_solver = field_solver_for_model(static_model)
    if stage_sources is not None and stage_sources.ohm is not None:
        base_solver = field_solver

        def field_solver(field_inputs, field_static, field_caches, **kwargs):
            ohm_inputs = kwargs.get("ohm_inputs")
            if ohm_inputs is not None:
                kwargs = {**kwargs, "ohm_inputs": add_external_ohm_source(ohm_inputs, stage_sources.ohm)}
            return base_solver(field_inputs, field_static, field_caches, **kwargs)

    outputs = evaluate_kinetic_field_stage(
        replace(
            inputs,
            field_inputs=field_inputs,
            field_initial_guess=field_guess,
        ),
        static_plan=static_model.plans["static_vlasov"],
        collision_plan=static_model.plans["collision"],
        induction_plan=static_model.plans["induction"],
        field_solver=field_solver,
    )
    return add_external_kinetic_source_to_outputs(
        outputs,
        None if stage_sources is None else stage_sources.kinetic,
    )


def _solve_fields_for_state_with_optional_source(
    static_model,
    state,
    *,
    initial_guess,
    maxwell_source,
    materialize: bool,
):
    if maxwell_source is None:
        return solve_fields_for_state(
            static_model,
            state,
            initial_guess=initial_guess,
            materialize=materialize,
        )
    return solve_fields_for_state(
        static_model,
        state,
        initial_guess=initial_guess,
        maxwell_source=maxwell_source,
        materialize=materialize,
    )


def state_update(state: DynamicState, derivative, scale: float, time: float) -> DynamicState:
    """Apply one RK weighted derivative update."""

    return replace(
        state,
        time=float(time),
        distribution=jnp.asarray(state.distribution, dtype=jnp.float64)
        + jnp.asarray(scale, dtype=jnp.float64) * jnp.asarray(derivative, dtype=jnp.float64),
    )
