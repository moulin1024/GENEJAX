"""Field-solver placement contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from genejax_refactor.sharding import (
    CommunicationPlan,
    ShardingLayout,
    combine_requirements,
    requires_gather,
)

FieldSolverPlacementMode = Literal["local", "delegated"]
FieldSolverDeviceRole = Literal["default", "field_solver"]


@dataclass(frozen=True)
class FieldSolverPlacement:
    """Describe how a stage delegates field-solver work."""

    mode: FieldSolverPlacementMode = "local"
    device_role: FieldSolverDeviceRole = "default"
    replicated_inputs: bool = True
    returns_global_fields: bool = True

    def __post_init__(self) -> None:
        if self.mode not in ("local", "delegated"):
            raise ValueError("field solver placement mode must be 'local' or 'delegated'")
        if self.device_role not in ("default", "field_solver"):
            raise ValueError("field solver device_role must be 'default' or 'field_solver'")


def field_solver_communication_plan(
    placement: FieldSolverPlacement,
    layout: ShardingLayout | None,
    *,
    field_axes: tuple[str, ...] = ("phi", "mesh"),
) -> CommunicationPlan:
    """Declare communication required by the field-solver placement."""

    if layout is None or layout.process_count == 1:
        return CommunicationPlan()
    requirements = []
    for axis_name in field_axes:
        axis = layout.axis(axis_name)
        if axis.local_size == axis.global_size:
            continue
        if placement.replicated_inputs or placement.mode == "delegated":
            requirements.append(requires_gather(axis_name, target="process"))
        if placement.returns_global_fields:
            requirements.append(requires_gather(axis_name, target="all"))
    return combine_requirements(*requirements)
