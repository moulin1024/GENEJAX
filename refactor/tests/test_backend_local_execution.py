from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from genejax_refactor.backend import (
    LocalCommunicationError,
    broadcast_to_prepared_ranks,
    execute_local_communication_actions,
    gather_prepared_distribution,
    lower_communication_plan,
    run_local_data_movement,
)
from genejax_refactor.backend.types import LoweredArray
from genejax_refactor.field_solver import FieldSolverPlacement, field_solver_communication_plan
from genejax_refactor.model import StaticModel
from genejax_refactor.runtime import RuntimePlan, prepare_execution, prepare_runtime_plan
from genejax_refactor.sharding import (
    AxisShardingSpec,
    CommunicationPlan,
    ProcessInfo,
    ShardingSpec,
    requires_gather,
    requires_halo,
    requires_reduction,
)
from genejax_refactor.state import StateAllocationSpec, allocate_dynamic_state

AXIS_SIZES = {
    "phi": 8,
    "species": 1,
    "mesh": 1,
    "v_parallel": 1,
    "mu": 1,
}


def test_local_execution_gathers_prepared_rank_distributions() -> None:
    executions = _prepared_rank_executions()

    result = gather_prepared_distribution(executions)

    assert result.output_storage == "global"
    assert result.output_shape == (8, 1, 1, 1, 1)
    np.testing.assert_array_equal(result.output.payload[:, 0, 0, 0, 0], np.arange(8))


def test_local_execution_runs_gather_and_broadcast() -> None:
    executions = _prepared_rank_executions()

    result = run_local_data_movement(executions, broadcast=True)

    assert result.gather is not None
    assert result.broadcast is not None
    assert len(result.broadcast.output) == 2
    for _, lowered in result.broadcast.output:
        assert lowered.storage == "global"
        np.testing.assert_array_equal(lowered.payload[:, 0, 0, 0, 0], np.arange(8))


def test_local_execution_broadcasts_explicit_global_array_to_prepared_ranks() -> None:
    executions = _prepared_rank_executions()
    global_array = LoweredArray(
        name="phi",
        storage="global",
        axis_names=("phi", "species", "mesh", "v_parallel", "mu"),
        global_shape=(8, 1, 1, 1, 1),
        local_shape=(8, 1, 1, 1, 1),
        payload=np.arange(8).reshape((8, 1, 1, 1, 1)),
    )

    result = broadcast_to_prepared_ranks(global_array, executions)

    assert result.output_shape == (8, 1, 1, 1, 1)
    assert len(result.output) == 2


def test_local_execution_rejects_missing_rank() -> None:
    executions = _prepared_rank_executions()

    with pytest.raises(LocalCommunicationError, match="coverage"):
        gather_prepared_distribution(executions[:1])


def test_local_execution_rejects_missing_gather_action() -> None:
    executions = _prepared_rank_executions()
    without_actions = replace(
        executions[0],
        executable=replace(executions[0].executable, communication_actions=()),
    )

    with pytest.raises(LocalCommunicationError, match="missing"):
        gather_prepared_distribution((without_actions, executions[1]))


def test_local_runner_executes_shared_action_sequence() -> None:
    communication = CommunicationPlan(
        (
            requires_halo("phi", 1, boundary="none"),
            requires_reduction("phi", operation="sum"),
            requires_gather("phi"),
        )
    )
    executions = _with_communication_actions(
        _prepared_rank_executions(),
        lower_communication_plan(communication),
    )

    result = execute_local_communication_actions(executions)

    assert [item.action.kind for item in result.results] == [
        "halo_exchange",
        "reduction",
        "gather",
    ]
    np.testing.assert_array_equal(
        dict(result.by_kind("halo_exchange")[0].output)[1].payload[:, 0, 0, 0, 0],
        np.arange(3, 8),
    )
    assert result.by_kind("reduction")[0].output.payload.item() == np.sum(np.arange(8))
    np.testing.assert_array_equal(
        result.by_kind("gather")[0].output.payload[:, 0, 0, 0, 0],
        np.arange(8),
    )


def test_local_runner_rejects_mismatched_action_sequences() -> None:
    executions = _with_communication_actions(
        _prepared_rank_executions(),
        lower_communication_plan(CommunicationPlan((requires_gather("phi"),))),
    )
    mismatched = replace(
        executions[1],
        executable=replace(executions[1].executable, communication_actions=()),
    )

    with pytest.raises(LocalCommunicationError, match="share communication actions"):
        execute_local_communication_actions((executions[0], mismatched))


def _with_communication_actions(executions, actions):
    return tuple(
        replace(execution, executable=replace(execution.executable, communication_actions=actions))
        for execution in executions
    )


def _prepared_rank_executions():
    placement = FieldSolverPlacement(mode="delegated", device_role="field_solver")
    spec = ShardingSpec((AxisShardingSpec("phi", parts=2),))
    base_plan = RuntimePlan(
        static_model=StaticModel(field_solver_placement=placement),
        dt=0.25,
        sharding_spec=spec,
    )
    executions = []
    for rank in (0, 1):
        prepared = prepare_runtime_plan(base_plan, AXIS_SIZES, process_info=ProcessInfo(rank, 2))
        communication = field_solver_communication_plan(
            placement,
            prepared.sharding_layout,
        )
        state = allocate_dynamic_state(
            prepared.sharding_layout,
            spec=StateAllocationSpec(field_names=()),
        )
        state = _with_payload(state, rank)
        executions.append(
            prepare_execution(
                base_plan,
                AXIS_SIZES,
                state=state,
                process_info=ProcessInfo(rank, 2),
                communication_plan=communication,
            )
        )
    return tuple(executions)


def _with_payload(state, rank):
    start = rank * 4
    payload = np.arange(start, start + 4).reshape((4, 1, 1, 1, 1))
    distribution = replace(state.distribution, array=payload)
    return replace(state, distribution=distribution)
