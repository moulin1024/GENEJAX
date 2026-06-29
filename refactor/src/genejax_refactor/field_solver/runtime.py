"""Runtime field-solve helpers shared by workflows and timestep runners."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from genejax_refactor.field_solver.inputs import build_maxwell_field_inputs
from genejax_refactor.field_solver.stage import (
    FieldInitialGuess,
    FieldSolveOutputs,
    GMGPolicy,
    solve_field_stage,
    solve_field_stage_direct,
)
from genejax_refactor.model import StaticModel
from genejax_refactor.state import DynamicState, FieldState
from genejax_refactor.timestep.source_injection import add_external_maxwell_source


def field_solver_for_model(static_model: StaticModel):
    """Return the field solver selected by ``static_model`` policy."""

    field_policy = static_model.policies["field"]
    runner = field_policy.get("runner")
    if runner is not None:
        return runner
    solver = str(field_policy["solver"])
    if solver == "direct":
        return _direct_field_solver
    if solver == "gmg":
        return _gmg_field_solver_for_policy(static_model.policies["field"]["policy"])
    raise ValueError(f"unsupported field solver policy: {solver!r}")


def solve_fields_for_state(
    static_model: StaticModel,
    state: DynamicState,
    *,
    initial_guess: FieldInitialGuess | None = None,
    maxwell_source=None,
    materialize: bool = True,
) -> DynamicState:
    """Return ``state`` with solved Maxwell fields for its distribution."""

    field_inputs = build_maxwell_field_inputs(state.distribution, static_model.field_inputs_static)
    field_inputs = add_external_maxwell_source(field_inputs, maxwell_source)
    fields = field_solver_for_model(static_model)(
        field_inputs,
        static_model.field_static,
        static_model.field_caches,
        initial_guess=initial_guess,
    )
    return replace(
        state,
        fields=FieldState(
            phi=_field_array(fields.phi, materialize=materialize),
            apar=_field_array(fields.apar, materialize=materialize),
            bpar=_field_array(fields.bpar, materialize=materialize),
            epar=_field_array(
                state.fields.epar if fields.epar is None else fields.epar,
                materialize=materialize,
            ),
        ),
    )


def field_initial_guess_from_state(state: DynamicState) -> FieldInitialGuess:
    """Build a field initial guess from a runtime state."""

    return FieldInitialGuess(
        phi=state.fields.phi,
        apar=state.fields.apar,
        epar=state.fields.epar,
    )


def field_initial_guess_from_outputs(fields: FieldSolveOutputs) -> FieldInitialGuess:
    """Build the next field initial guess from field solve outputs."""

    return FieldInitialGuess(
        phi=fields.phi,
        apar=fields.apar,
        epar=fields.epar,
    )


def _direct_field_solver(field_inputs, field_static, field_caches, **kwargs) -> FieldSolveOutputs:
    return solve_field_stage_direct(field_inputs, field_static, field_caches, **kwargs)


def _gmg_field_solver_for_policy(policy: GMGPolicy):
    def solve(field_inputs, field_static, field_caches, **kwargs) -> FieldSolveOutputs:
        kwargs.pop("policy", None)
        return solve_field_stage(field_inputs, field_static, field_caches, policy=policy, **kwargs)

    return solve


def _field_array(value, *, materialize: bool):
    if value is None:
        return None
    if materialize:
        return np.asarray(value)
    return jnp.asarray(value, dtype=jnp.float64)
