"""GENEX-compatible RK4 stage protocol."""

from __future__ import annotations

from typing import Any, Callable

import jax.numpy as jnp

from genejax.numerics.time_integration import (
    CLASSICAL_RK4,
    CLASSICAL_RK4_STEPPER,
    Rk4Tableau,
    explicit_runge_kutta_step,
)

from genejax.gyrokinetics.diagnostics import RhsDiagnostics, Rk4StageDiagnostics, StepDiagnostics
from ..equations.fields import maxwell_sources, solve_field_equations
from ..equations.rhs import gyrokinetic_rhs
from ..operators import collision_parameters
from genejax.gyrokinetics.state import KineticDistribution, PlasmaState, with_fields
from genejax.gyrokinetics.system import GyrokineticSystem


def rk4_step(
    state: PlasmaState,
    system: GyrokineticSystem,
) -> tuple[PlasmaState, StepDiagnostics]:
    """Advance one gyrokinetic timestep with the GENEX RK4 stage ordering."""


    dt = system.numerics.timestep
    collision_context = collision_parameters(state, system)

    step_result = CLASSICAL_RK4_STEPPER.step(
        genex_gyrokinetic_stage_term,
        state,
        t0=state.time,
        dt=dt,
        args=(
            system,
            collision_context,
        ),
        state_update=lambda base, rhs, scale, time: _state_plus_distribution_rhs(
            base,
            rhs,
            scale=scale,
            time=time,
            step_index=state.step_index,
        ),
    )
    finished_input = step_result.state
    previous_rhs = step_result.derivative
    stage_reports = tuple(
        Rk4StageDiagnostics(stage=index, rhs=diagnostics)
        for index, diagnostics in enumerate(step_result.stage_diagnostics, start=1)
    )
    finished_input = finished_input._replace(time=state.time + dt, step_index=state.step_index + 1)
    final_sources = maxwell_sources(finished_input, system)
    final_fields, final_field_info = solve_field_equations(finished_input, system, final_sources)
    finished = with_fields(finished_input, final_fields)
    diagnostics = StepDiagnostics(
        schema="genejax.gyrokinetics.rk4.gyrokinetic.v1",
        dt=dt,
        stages=tuple(stage_reports),
        final_field_equations=final_field_info,
        rhs_max_abs=jnp.max(jnp.abs(previous_rhs)) if previous_rhs is not None else 0.0,
    )
    return finished, diagnostics


def rk4_integrate(
    initial,
    *,
    dt,
    stage_rhs: Callable[[Any, int], tuple[Any, RhsDiagnostics]],
    add_scaled: Callable[[Any, Any, Any, float], Any],
    tableau: Rk4Tableau = CLASSICAL_RK4,
):
    """Apply RK4 accumulation to an arbitrary physics state-like object."""

    t0 = getattr(initial, "time", 0.0)

    def term(_t, y, _args, *, stage_index: int):
        return stage_rhs(y, stage_index)

    def state_update(base, rhs, scale, time):
        node = (time - t0) / dt
        return add_scaled(base, rhs, scale, node)

    result = explicit_runge_kutta_step(
        term,
        initial,
        t0=t0,
        dt=dt,
        state_update=state_update,
        tableau=tableau,
    )
    stage_reports = tuple(
        Rk4StageDiagnostics(stage=index, rhs=diagnostics)
        for index, diagnostics in enumerate(result.stage_diagnostics, start=1)
    )
    return result.state, result.derivative, stage_reports


def genex_gyrokinetic_stage_term(
    _time,
    state: PlasmaState,
    args,
    *,
    stage_index: int,
) -> tuple[Any, RhsDiagnostics]:
    """Diffrax-like term wrapper for the GENEX gyrokinetic stage."""

    system, collision_context = args
    return genex_gyrokinetic_stage(
        state,
        system,
        stage_index=stage_index,
        collision_context=collision_context,
    )


def genex_gyrokinetic_stage(
    state: PlasmaState,
    system: GyrokineticSystem,
    *,
    stage_index: int,
    collision_context=None,
) -> tuple[Any, RhsDiagnostics]:
    """Evaluate the GENEX-compatible RHS for one RK4 stage."""

    return gyrokinetic_rhs(
        state,
        system,
        solve_fields_before_rhs=stage_index != 1,
        collision_context=collision_context,
    )


def _state_plus_distribution_rhs(
    state: PlasmaState,
    rhs,
    *,
    scale,
    time,
    step_index,
) -> PlasmaState:
    return state._replace(
        time=time,
        step_index=step_index,
        distribution=KineticDistribution(values=state.distribution.values + scale * rhs),
    )
