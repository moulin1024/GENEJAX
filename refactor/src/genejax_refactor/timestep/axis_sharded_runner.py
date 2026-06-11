"""Axis-sharded timestep runner for local/JAX gather-materialize paths."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax.numpy as jnp

from genejax_refactor.backend import (
    execute_jax_communication_actions,
    execute_local_communication_actions,
)
from genejax_refactor.numerics.time_integration import StepResult
from genejax_refactor.runtime import RuntimePlan, prepare_execution, step_sharded_kinetic_field_rk
from genejax_refactor.runtime.materialization import (
    gather_state_from_axis,
    local_rank_layouts,
    split_state_by_axis,
)
from genejax_refactor.sharding import (
    CommunicationPlan,
    ProcessInfo,
    requires_gather,
)
from genejax_refactor.state import DynamicState
from genejax_refactor.timestep.direct_runner import evaluate_direct_stage, state_update
from genejax_refactor.workflows.field_runtime import (
    field_initial_guess_from_outputs,
    field_initial_guess_from_state,
    solve_fields_for_state,
)


def step_axis_sharded_case(plan: RuntimePlan, state: DynamicState):
    """Advance one state through the axis-sharded gather-materialize runner."""

    static_model = plan.static_model

    axis = _metadata_value(plan.metadata, "runtime")
    backend = _metadata_value(plan.metadata, "distributed_backend")
    parts = int(_metadata_value(plan.metadata, "sharding_parts"))
    axis_sizes = _axis_sizes_from_model(static_model)
    layouts = local_rank_layouts(axis_sizes, axis=axis, parts=parts)
    prepared_by_stage = {}
    previous_field_guess = field_initial_guess_from_state(state)
    communication_plan = CommunicationPlan((requires_gather(axis),))

    def prepared_execution_builder(stage_state, stage_index: int, stage_time: float):
        rank_states = split_state_by_axis(stage_state, layouts, axis=axis)
        prepared = tuple(
            prepare_execution(
                plan,
                axis_sizes,
                state=_state_for_distributed_backend(rank_state, backend),
                process_info=ProcessInfo(
                    rank_state.sharding_layout.process_index,
                    rank_state.sharding_layout.process_count,
                ),
                communication_plan=communication_plan,
                backend="jax" if backend == "jax" else "fake",
            )
            for rank_state in rank_states
        )
        prepared_by_stage[stage_index] = prepared
        return prepared

    def stage_evaluator(stage_state, communication):
        nonlocal previous_field_guess
        stage_index = len(prepared_by_stage)
        stage_time = float(stage_state.time)
        global_distribution = communication.field_solver_input.payload
        stage_state = replace(stage_state, distribution=jnp.asarray(global_distribution, dtype=jnp.float64))
        if stage_index != 1:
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
        previous_field_guess = field_initial_guess_from_outputs(outputs.fields)
        return outputs

    sharded = step_sharded_kinetic_field_rk(
        state,
        t0=state.time,
        dt=plan.dt,
        prepared_execution_builder=prepared_execution_builder,
        stage_evaluator=stage_evaluator,
        state_update=state_update,
        communication_runner=execute_jax_communication_actions
        if backend == "jax"
        else execute_local_communication_actions,
    )
    next_state = replace(
        sharded.state,
        time=float(state.time + plan.dt),
        step=int(state.step + 1),
        fields=replace(sharded.state.fields, epar=previous_field_guess.epar),
    )
    final_state = solve_fields_for_state(
        static_model,
        next_state,
        initial_guess=previous_field_guess,
    )
    rank_states = split_state_by_axis(final_state, layouts, axis=axis)
    final_state = gather_state_from_axis(rank_states, axis=axis, fields=final_state.fields)
    return StepResult(
        state=final_state,
        derivative=sharded.stage_records[-1].output.full.total,
        stage_diagnostics=tuple(
            {
                "stage": record.stage_index,
                "direct": diagnostic,
                "communication": record.communication_report,
            }
            for record, diagnostic in zip(sharded.stage_records, sharded.stage_diagnostics, strict=True)
        ),
    )


def _state_for_distributed_backend(state: DynamicState, backend: str) -> DynamicState:
    if backend != "jax":
        return state
    return replace(state, distribution=jnp.asarray(state.distribution, dtype=jnp.float64))


def _metadata_value(metadata: tuple[tuple[str, Any], ...], key: str) -> Any:
    for name, value in metadata:
        if name == key:
            return value
    raise KeyError(key)


def _axis_sizes_from_model(static_model) -> dict[str, int]:
    mesh = static_model.mesh
    velocity = static_model.velocity_grid
    return {
        "phi": int(mesh["n_phi"]),
        "species": len(static_model.species),
        "mesh": int(mesh["n_mesh"]),
        "v_parallel": int(velocity.vp.size),
        "mu": int(velocity.mu.size),
    }
