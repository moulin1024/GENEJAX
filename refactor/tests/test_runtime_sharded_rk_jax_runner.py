from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from genejax_refactor.backend import (  # noqa: E402
    BackendCapabilities,
    execute_jax_communication_actions,
    lower_communication_plan,
)
from genejax_refactor.backend.types import (  # noqa: E402
    ExecutableStage,
    LoweredArray,
    LoweredRuntimePlan,
    LoweredState,
)
from genejax_refactor.model import StaticModel  # noqa: E402
from genejax_refactor.runtime import RuntimePlan, step_sharded_kinetic_field_rk  # noqa: E402
from genejax_refactor.sharding import (  # noqa: E402
    AxisPartition,
    CommunicationPlan,
    ShardingLayout,
    requires_gather,
)
from genejax_refactor.state import DynamicState  # noqa: E402


def test_sharded_rk4_can_inject_jax_communication_runner() -> None:
    state = DynamicState(time=0.0, step=0, distribution=np.arange(8, dtype=float))
    plan = RuntimePlan(StaticModel(), dt=0.25)

    def prepared_execution_builder(stage_state, stage_index: int, stage_time: float):
        return _prepared_executions(np.asarray(stage_state.distribution))

    def stage_evaluator(stage_state, communication):
        np.testing.assert_array_equal(
            np.asarray(communication.field_solver_input.payload),
            np.asarray(stage_state.distribution),
        )
        return SimpleNamespace(
            full=SimpleNamespace(total=np.ones_like(stage_state.distribution)),
            diagnostics={"storage": communication.field_solver_input.storage},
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
        communication_runner=execute_jax_communication_actions,
    )

    np.testing.assert_allclose(result.state.distribution, state.distribution + plan.dt)
    assert all(
        record.communication_report.applied.field_solver_input_storage == "backend"
        for record in result.stage_records
    )


def _prepared_executions(global_payload):
    actions = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))
    return tuple(
        SimpleNamespace(
            executable=ExecutableStage(
                name="stage",
                lowered_plan=LoweredRuntimePlan("jax", BackendCapabilities(kind="jax")),
                lowered_state=LoweredState(
                    distribution=LoweredArray(
                        "distribution",
                        "backend",
                        ("phi",),
                        (8,),
                        (4,),
                        jax.numpy.asarray(global_payload[start:end]),
                        _layout(rank, start, end),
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
