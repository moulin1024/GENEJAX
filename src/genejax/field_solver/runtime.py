"""Runtime field-solve helpers shared by workflows and timestep runners."""

from __future__ import annotations

from dataclasses import replace

import jax.numpy as jnp
import numpy as np

from genejax.field_solver.inputs import build_maxwell_field_inputs
from genejax.field_solver.stage import (
    FieldInitialGuess,
    FieldSolveOutputs,
    FieldSolvePolicy,
    solve_field_stage,
    solve_field_stage_direct,
)
from genejax.model import StaticModel
from genejax.state import DynamicState, FieldState

_SOLVER_FACTORIES: dict[str, object] = {}


def register_field_solver_factory(name: str, factory) -> None:
    """Register a backend-provided field solver factory by policy name."""

    _SOLVER_FACTORIES[str(name).strip().lower()] = factory


def field_solver_for_model(static_model: StaticModel):
    """Return the field solver selected by ``static_model`` policy."""

    field_policy = static_model.policies["field"]
    solver = str(field_policy["solver"])
    if solver == "direct":
        return _direct_field_solver
    factory = _SOLVER_FACTORIES.get(solver)
    if factory is not None:
        return factory(static_model)
    if solver == "hypre":
        return _hypre_field_solver_for_policy(static_model.policies["field"]["policy"])
    raise ValueError(f"unsupported field solver policy: {solver!r}")


def solve_fields_for_state(
    static_model: StaticModel,
    state: DynamicState,
    *,
    initial_guess: FieldInitialGuess | None = None,
    materialize: bool = True,
    field_solver=None,
    field_input_builder=None,
) -> DynamicState:
    """Return ``state`` with solved Maxwell fields for its distribution."""

    field_inputs = (field_input_builder or build_maxwell_field_inputs)(
        state.distribution, static_model.field_inputs_static,
    )
    if static_model.prescribed_sources is not None:
        qn, amp, bpar = static_model.prescribed_sources.maxwell(jnp.asarray(state.time))
        field_inputs = replace(
            field_inputs,
            b_qn=field_inputs.b_qn + qn,
            b_amps_law=field_inputs.b_amps_law + amp,
            b_bpar=field_inputs.b_bpar + bpar,
        )
    fields = (field_solver or field_solver_for_model(static_model))(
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


def _hypre_field_solver_for_policy(policy: FieldSolvePolicy):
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
