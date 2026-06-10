from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from genejax_refactor.backend import BackendCapabilities, lower_communication_plan
from genejax_refactor.backend.types import (
    ExecutableStage,
    LoweredArray,
    LoweredRuntimePlan,
    LoweredState,
)
from genejax_refactor.model import StaticModel
from genejax_refactor.runtime import RuntimePlan, step_sharded_kinetic_field_rk
from genejax_refactor.sharding import (
    AxisPartition,
    CommunicationPlan,
    ShardingLayout,
    requires_gather,
)
from genejax_refactor.state import DynamicState


def test_sharded_rk4_applies_communication_at_every_stage() -> None:
    state = DynamicState(time=0.0, step=0, distribution=np.arange(8, dtype=float))
    plan = RuntimePlan(StaticModel(), dt=0.25)
    stage_indices = []

    def prepared_execution_builder(stage_state, stage_index: int, stage_time: float):
        stage_indices.append((stage_index, stage_time))
        return _prepared_executions(np.asarray(stage_state.distribution))

    def stage_evaluator(stage_state, communication):
        np.testing.assert_array_equal(
            communication.field_solver_input.payload,
            np.asarray(stage_state.distribution),
        )
        return SimpleNamespace(
            full=SimpleNamespace(total=np.ones_like(stage_state.distribution) * 2.0),
            diagnostics={"gather_shape": communication.field_solver_input.global_shape},
        )

    def state_update(stage_state, derivative, scale, time):
        return replace(stage_state, distribution=stage_state.distribution + scale * derivative)

    result = step_sharded_kinetic_field_rk(
        state,
        t0=state.time,
        dt=plan.dt,
        prepared_execution_builder=prepared_execution_builder,
        stage_evaluator=stage_evaluator,
        state_update=state_update,
    )

    np.testing.assert_allclose(result.state.distribution, state.distribution + plan.dt * 2.0)
    assert [index for index, _ in stage_indices] == [1, 2, 3, 4]
    assert len(result.stage_records) == 4
    assert all(record.communication.field_solver_input.global_shape == (8,) for record in result.stage_records)
    assert [record.communication_report.stage_index for record in result.stage_records] == [1, 2, 3, 4]
    for record in result.stage_records:
        report = record.communication_report
        assert [action.kind for action in report.required_actions] == ["gather"]
        assert [action.kind for action in report.executed_actions] == ["gather"]
        assert report.executed_actions[0].output_shape == (8,)
        assert report.applied.field_solver_input_shape == (8,)
        assert report.applied.field_solver_input_storage == "global"


def _prepared_executions(global_payload):
    actions = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))
    return tuple(
        SimpleNamespace(
            executable=ExecutableStage(
                name="stage",
                lowered_plan=LoweredRuntimePlan("fake", BackendCapabilities()),
                lowered_state=LoweredState(
                    distribution=LoweredArray(
                        name="distribution",
                        storage="local",
                        axis_names=("phi",),
                        global_shape=(8,),
                        local_shape=(4,),
                        payload=global_payload[start:end],
                        layout=_layout(rank, start, end),
                    ),
                    layout=_layout(rank, start, end),
                ),
                communication_actions=actions,
                validated=True,
            )
        )
        for rank, start, end in ((0, 0, 4), (1, 4, 8))
    )


def _layout(rank: int, start: int, end: int) -> ShardingLayout:
    return ShardingLayout(
        axes=(AxisPartition("phi", 8, start, end),),
        process_index=rank,
        process_count=2,
    )
