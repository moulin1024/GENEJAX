from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from genejax_refactor.backend import BackendCapabilities, lower_communication_plan
from genejax_refactor.backend.types import (
    ExecutableStage,
    LoweredArray,
    LoweredRuntimePlan,
    LoweredState,
)
from genejax_refactor.model import StaticModel
from genejax_refactor.numerics.time_integration import CLASSICAL_RK4_STEPPER
from genejax_refactor.runtime import RuntimePlan, step_sharded_kinetic_field_rk
from genejax_refactor.sharding import (
    AxisPartition,
    CommunicationPlan,
    ShardingLayout,
    requires_gather,
)
from genejax_refactor.state import DynamicState


@pytest.mark.parametrize(
    ("size", "splits"),
    [
        (8, ((0, 4), (4, 8))),
        (11, ((0, 6), (6, 11))),
    ],
)
def test_sharded_rk4_matches_single_process_reference(size: int, splits) -> None:
    state = DynamicState(
        time=0.0,
        step=0,
        distribution=np.linspace(-1.0, 1.0, size),
    )
    plan = RuntimePlan(StaticModel(), dt=0.125)

    sharded = _run_sharded_reference(state, plan.dt, splits)
    single = _run_single_reference(state, plan.dt)

    np.testing.assert_allclose(sharded.state.distribution, single.distribution)
    assert len(sharded.stage_records) == 4
    assert [record.communication_report.stage_index for record in sharded.stage_records] == [1, 2, 3, 4]
    for record in sharded.stage_records:
        report = record.communication_report
        assert [action.kind for action in report.required_actions] == ["gather"]
        assert [action.kind for action in report.executed_actions] == ["gather"]
        assert report.applied.field_solver_input_shape == (size,)
        assert report.applied.field_solver_input_storage == "global"


def _run_sharded_reference(state: DynamicState, dt: float, splits):
    def prepared_execution_builder(stage_state, stage_index: int, stage_time: float):
        return _prepared_executions(np.asarray(stage_state.distribution), splits)

    def stage_evaluator(stage_state, communication):
        gathered = communication.field_solver_input.payload
        np.testing.assert_array_equal(gathered, np.asarray(stage_state.distribution))
        return SimpleNamespace(
            full=SimpleNamespace(total=_rhs(gathered)),
            diagnostics={"field_solver_input_shape": communication.field_solver_input.global_shape},
        )

    return step_sharded_kinetic_field_rk(
        state,
        t0=state.time,
        dt=dt,
        prepared_execution_builder=prepared_execution_builder,
        stage_evaluator=stage_evaluator,
        state_update=_state_update,
    )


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


def _prepared_executions(global_payload, splits):
    actions = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))
    size = len(global_payload)
    return tuple(
        SimpleNamespace(
            executable=ExecutableStage(
                name="stage",
                lowered_plan=LoweredRuntimePlan("fake", BackendCapabilities()),
                lowered_state=LoweredState(
                    distribution=LoweredArray(
                        "distribution",
                        "local",
                        ("phi",),
                        (size,),
                        (end - start,),
                        global_payload[start:end],
                        _layout(rank, size, start, end),
                    ),
                    layout=_layout(rank, size, start, end),
                ),
                communication_actions=actions,
                validated=True,
            )
        )
        for rank, (start, end) in enumerate(splits)
    )


def _rhs(distribution):
    return -0.5 * distribution + np.mean(distribution)


def _state_update(state, derivative, scale, time):
    return replace(state, distribution=state.distribution + scale * derivative)


def _layout(rank: int, size: int, start: int, end: int) -> ShardingLayout:
    return ShardingLayout(
        axes=(AxisPartition("phi", size, start, end),),
        process_index=rank,
        process_count=2,
    )
