from __future__ import annotations

import pytest

from genejax_refactor.field_solver import FieldSolverPlacement, field_solver_communication_plan
from genejax_refactor.sharding import (
    AxisPartition,
    ShardingLayout,
    requires_gather,
    single_process_layout,
)


def test_field_solver_placement_defaults_to_local_single_device() -> None:
    placement = FieldSolverPlacement()

    assert placement.mode == "local"
    assert placement.device_role == "default"
    assert placement.replicated_inputs is True
    assert placement.returns_global_fields is True


def test_field_solver_placement_can_describe_delegated_solver_role() -> None:
    placement = FieldSolverPlacement(
        mode="delegated",
        device_role="field_solver",
        replicated_inputs=True,
        returns_global_fields=True,
    )

    assert placement.mode == "delegated"
    assert placement.device_role == "field_solver"


def test_field_solver_placement_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="mode"):
        FieldSolverPlacement(mode="sharded")

    with pytest.raises(ValueError, match="device_role"):
        FieldSolverPlacement(device_role="worker")


def test_field_solver_placement_declares_no_communication_for_single_process() -> None:
    plan = field_solver_communication_plan(
        FieldSolverPlacement(mode="delegated", device_role="field_solver"),
        single_process_layout({"phi": 4, "mesh": 8}),
    )

    assert plan.requirements == ()


def test_delegated_field_solver_declares_gather_for_partitioned_field_axis() -> None:
    layout = ShardingLayout(
        axes=(
            AxisPartition("phi", 8, 0, 4),
            AxisPartition("mesh", 16, 0, 16),
        ),
        process_index=0,
        process_count=2,
    )

    plan = field_solver_communication_plan(
        FieldSolverPlacement(mode="delegated", device_role="field_solver"),
        layout,
    )

    assert plan.requirements == (
        requires_gather("phi", target="process"),
        requires_gather("phi", target="all"),
    )
