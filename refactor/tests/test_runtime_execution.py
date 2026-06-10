from __future__ import annotations

from genejax_refactor.backend import BackendCapabilities
from genejax_refactor.field_solver import FieldSolverPlacement, field_solver_communication_plan
from genejax_refactor.model import StaticModel
from genejax_refactor.runtime import RuntimePlan, prepare_execution, prepare_runtime_plan
from genejax_refactor.sharding import AxisShardingSpec, ProcessInfo, ShardingSpec
from genejax_refactor.state import allocate_dynamic_state

AXIS_SIZES = {
    "phi": 8,
    "species": 1,
    "mesh": 4,
    "v_parallel": 2,
    "mu": 1,
}


def test_prepare_execution_builds_validated_fake_executable_for_sharded_rank() -> None:
    placement = FieldSolverPlacement(mode="delegated", device_role="field_solver")
    spec = ShardingSpec((AxisShardingSpec("phi", parts=2),))
    base_plan = RuntimePlan(
        static_model=StaticModel(field_solver_placement=placement),
        dt=0.25,
        sharding_spec=spec,
    )
    expected_plan = prepare_runtime_plan(
        base_plan,
        AXIS_SIZES,
        process_info=ProcessInfo(1, 2),
    )
    gather_plan = field_solver_communication_plan(placement, expected_plan.sharding_layout)
    state = allocate_dynamic_state(expected_plan.sharding_layout)

    execution = prepare_execution(
        base_plan,
        AXIS_SIZES,
        state=state,
        process_info=ProcessInfo(1, 2),
        communication_plan=gather_plan,
    )

    assert execution.plan.sharding_layout == expected_plan.sharding_layout
    assert execution.stage_inputs.sharding_layout == expected_plan.sharding_layout
    assert execution.executable.validated is True
    assert execution.executable.lowered_state.distribution.local_shape == (4, 1, 4, 2, 1)
    assert [action.kind for action in execution.executable.communication_actions] == [
        "gather",
        "gather",
    ]
    assert execution.executable.run() is execution.executable.lowered_state


def test_prepare_execution_auto_declares_field_solver_communication() -> None:
    placement = FieldSolverPlacement(mode="delegated", device_role="field_solver")
    spec = ShardingSpec((AxisShardingSpec("phi", parts=2),))
    plan = RuntimePlan(
        static_model=StaticModel(field_solver_placement=placement),
        dt=0.25,
        sharding_spec=spec,
    )

    execution = prepare_execution(
        plan,
        AXIS_SIZES,
        process_info=ProcessInfo(0, 2),
    )

    assert [action.kind for action in execution.executable.communication_actions] == [
        "gather",
        "gather",
    ]


def test_prepare_execution_can_attach_fake_communication_trace() -> None:
    placement = FieldSolverPlacement(mode="delegated", device_role="field_solver")
    spec = ShardingSpec((AxisShardingSpec("phi", parts=2),))
    base_plan = RuntimePlan(
        static_model=StaticModel(field_solver_placement=placement),
        dt=0.25,
        sharding_spec=spec,
    )
    expected_plan = prepare_runtime_plan(
        base_plan,
        AXIS_SIZES,
        process_info=ProcessInfo(0, 2),
    )
    gather_plan = field_solver_communication_plan(placement, expected_plan.sharding_layout)

    execution = prepare_execution(
        base_plan,
        AXIS_SIZES,
        process_info=ProcessInfo(0, 2),
        communication_plan=gather_plan,
        capabilities=BackendCapabilities(supports_gather=True),
        execute_fake_communication=True,
    )

    assert execution.executable.communication_trace is not None
    assert execution.executable.communication_trace.executed_count == 2
