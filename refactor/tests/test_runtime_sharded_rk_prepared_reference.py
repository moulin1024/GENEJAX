from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from genejax_refactor.field_solver import FieldSolverPlacement
from genejax_refactor.model import StaticModel
from genejax_refactor.numerics.time_integration import CLASSICAL_RK4_STEPPER
from genejax_refactor.runtime import (
    RuntimePlan,
    prepare_execution,
    prepare_runtime_plan,
    step_sharded_kinetic_field_rk,
)
from genejax_refactor.sharding import AxisShardingSpec, ProcessInfo, ShardingSpec
from genejax_refactor.state import (
    DynamicState,
    StateAllocationSpec,
    allocate_dynamic_state,
)


@pytest.mark.parametrize("phi_size", [8, 11])
def test_prepared_sharded_rk4_matches_single_process_reference(phi_size: int) -> None:
    axis_sizes = _axis_sizes(phi_size)
    state = DynamicState(
        time=0.0,
        step=0,
        distribution=np.linspace(-1.0, 1.0, phi_size).reshape((phi_size, 1, 1, 1, 1)),
    )
    plan = _runtime_plan()

    sharded = _run_prepared_sharded_reference(plan, axis_sizes, state)
    single = _run_single_reference(state, plan.dt)

    np.testing.assert_allclose(sharded.state.distribution, single.distribution)
    assert len(sharded.stage_records) == 4
    for record in sharded.stage_records:
        report = record.communication_report
        assert [action.kind for action in report.required_actions] == ["gather", "gather"]
        assert [action.kind for action in report.executed_actions] == ["gather", "gather"]
        assert report.applied.field_solver_input_shape == state.distribution.shape
        assert report.applied.field_solver_input_storage == "global"


def _run_prepared_sharded_reference(plan: RuntimePlan, axis_sizes, state: DynamicState):
    def prepared_execution_builder(stage_state, stage_index: int, stage_time: float):
        return tuple(
            prepare_execution(
                plan,
                axis_sizes,
                state=_rank_state(plan, axis_sizes, stage_state, process_info),
                process_info=process_info,
            )
            for process_info in (ProcessInfo(0, 2), ProcessInfo(1, 2))
        )

    def stage_evaluator(stage_state, communication):
        gathered = communication.field_solver_input.payload
        np.testing.assert_array_equal(gathered, stage_state.distribution)
        return SimpleNamespace(
            full=SimpleNamespace(total=_rhs(gathered)),
            diagnostics={"field_solver_input_shape": communication.field_solver_input.global_shape},
        )

    return step_sharded_kinetic_field_rk(
        state,
        t0=state.time,
        dt=plan.dt,
        prepared_execution_builder=prepared_execution_builder,
        stage_evaluator=stage_evaluator,
        state_update=_state_update,
    )


def _rank_state(
    plan: RuntimePlan,
    axis_sizes,
    stage_state: DynamicState,
    process_info: ProcessInfo,
) -> DynamicState:
    prepared_plan = prepare_runtime_plan(plan, axis_sizes, process_info=process_info)
    state = allocate_dynamic_state(
        prepared_plan.sharding_layout,
        time=stage_state.time,
        step=stage_state.step,
        spec=StateAllocationSpec(field_names=()),
    )
    phi_axis = prepared_plan.sharding_layout.axis("phi")
    distribution = replace(
        state.distribution,
        array=stage_state.distribution[phi_axis.local_start : phi_axis.local_end],
    )
    return replace(state, distribution=distribution)


def _run_single_reference(state: DynamicState, dt: float):
    def term(t, stage_state, args, *, stage_index: int):
        return _rhs(stage_state.distribution), {"stage": stage_index}

    return CLASSICAL_RK4_STEPPER.step(
        term,
        state,
        t0=state.time,
        dt=dt,
        state_update=_state_update,
    ).state


def _runtime_plan() -> RuntimePlan:
    return RuntimePlan(
        static_model=StaticModel(
            field_solver_placement=FieldSolverPlacement(mode="delegated"),
        ),
        dt=0.125,
        sharding_spec=ShardingSpec((AxisShardingSpec("phi", parts=2),)),
    )


def _rhs(distribution):
    return -0.5 * distribution + np.mean(distribution)


def _state_update(state, derivative, scale, time):
    return replace(state, distribution=state.distribution + scale * derivative)


def _axis_sizes(phi_size: int) -> dict[str, int]:
    return {
        "phi": phi_size,
        "species": 1,
        "mesh": 1,
        "v_parallel": 1,
        "mu": 1,
    }
