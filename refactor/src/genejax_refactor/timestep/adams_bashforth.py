"""Adams-Bashforth timestep runners."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp

from genejax_refactor.field_solver.runtime import (
    field_initial_guess_from_outputs,
    field_initial_guess_from_state,
)
from genejax_refactor.numerics.time_integration import StepResult
from genejax_refactor.runtime.types import RuntimePlan
from genejax_refactor.state import DynamicState, FieldState
from genejax_refactor.timestep.direct_runner import evaluate_direct_stage, step_direct_case


class AdamsBashforth4Runner:
    """Fourth-order Adams-Bashforth runner with RK4 startup."""

    def __init__(self, *, startup: str = "rk4") -> None:
        if startup != "rk4":
            raise ValueError("AB4 currently supports startup='rk4'")
        self.startup = startup
        self.rhs_history: list[Any] = []
        self.field_guess = None

    def step(self, plan: RuntimePlan, state: DynamicState) -> StepResult:
        state = self._ensure_initialized(plan, state)
        if len(self.rhs_history) < 4:
            result = step_direct_case(plan, state)
            endpoint_state, endpoint_rhs = self._evaluate_endpoint(plan, result.state)
            self._append_rhs(endpoint_rhs)
            return result._replace(
                state=endpoint_state,
                stage_diagnostics=(
                    *tuple(result.stage_diagnostics),
                    self._metadata("ab4_startup_rk4", field_solves=1),
                ),
            )

        distribution = ab4_predict(
            jnp.asarray(state.distribution, dtype=jnp.float64),
            float(plan.dt),
            self.rhs_history,
        )
        next_state = replace(
            state,
            distribution=distribution,
            time=float(state.time + plan.dt),
            step=int(state.step + 1),
        )
        endpoint_state, endpoint_rhs = self._evaluate_endpoint(plan, next_state)
        self._append_rhs(endpoint_rhs)
        return StepResult(
            state=endpoint_state,
            derivative=None,
            stage_diagnostics=(self._metadata("ab4", field_solves=1),),
        )

    def _ensure_initialized(self, plan: RuntimePlan, state: DynamicState) -> DynamicState:
        if self.rhs_history:
            return state
        endpoint_state, endpoint_rhs = self._evaluate_endpoint(plan, state)
        self._append_rhs(endpoint_rhs)
        return endpoint_state

    def _evaluate_endpoint(self, plan: RuntimePlan, state: DynamicState):
        outputs = evaluate_direct_stage(
            plan,
            state,
            stage_time=float(state.time),
            stage_index=0,
            field_guess=self.field_guess or field_initial_guess_from_state(state),
        )
        endpoint_state = replace(
            state,
            fields=FieldState(
                phi=outputs.fields.phi,
                apar=outputs.fields.apar,
                bpar=outputs.fields.bpar,
                epar=outputs.fields.epar,
            ),
        )
        self.field_guess = field_initial_guess_from_outputs(outputs.fields)
        return endpoint_state, outputs.full.total

    def _append_rhs(self, rhs) -> None:
        self.rhs_history.append(rhs)
        self.rhs_history = self.rhs_history[-4:]

    def _metadata(self, scheme: str, *, field_solves: int) -> dict[str, Any]:
        return {
            "time_scheme": scheme,
            "field_solves": int(field_solves),
            "rhs_history_count": len(self.rhs_history),
        }


def ab4_predict(state, dt, rhs_history):
    """Fourth-order Adams-Bashforth prediction from four RHS values."""

    if len(rhs_history) < 4:
        raise ValueError("AB4 requires at least four RHS history entries")
    g_nm3, g_nm2, g_nm1, g_n = rhs_history[-4:]
    return jnp.asarray(state) + (jnp.asarray(dt) / 24.0) * (
        55.0 * jnp.asarray(g_n)
        - 59.0 * jnp.asarray(g_nm1)
        + 37.0 * jnp.asarray(g_nm2)
        - 9.0 * jnp.asarray(g_nm3)
    )
