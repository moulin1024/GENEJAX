"""Field-solver data boundary validation."""

from __future__ import annotations

from genejax_refactor.field_solver.placement import (
    FieldSolverPlacement,
    field_solver_communication_plan,
)
from genejax_refactor.sharding import CommunicationPlan, ShardingLayout


def field_solver_requires_global_inputs(placement: FieldSolverPlacement) -> bool:
    """Return whether this placement expects global or replicated inputs."""

    return placement.mode in ("local", "delegated") and placement.replicated_inputs


def validate_field_solver_stage_boundary(
    placement: FieldSolverPlacement,
    layout: ShardingLayout | None,
    communication_plan: CommunicationPlan,
) -> None:
    """Validate communication declarations for the current field-solver mode."""

    if not field_solver_requires_global_inputs(placement):
        return
    required = field_solver_communication_plan(placement, layout)
    missing = tuple(
        requirement
        for requirement in required.requirements
        if requirement not in communication_plan.requirements
    )
    if missing:
        raise ValueError("field solver boundary requires gather communication")
