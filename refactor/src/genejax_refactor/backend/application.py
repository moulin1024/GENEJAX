"""Apply backend communication results to stage-facing records."""

from __future__ import annotations

from collections.abc import Iterable

from genejax_refactor.backend.adapter import CommunicationAdapterResult
from genejax_refactor.backend.errors import LocalCommunicationError
from genejax_refactor.backend.types import LoweredCommunicationAction
from genejax_refactor.sharding import AppliedCommunicationContext


def apply_communication_results(
    results: Iterable[CommunicationAdapterResult],
    *,
    required_actions: Iterable[LoweredCommunicationAction] = (),
) -> AppliedCommunicationContext:
    """Convert adapter results into a backend-neutral stage communication context."""

    results = tuple(results)
    _validate_required_results(results, tuple(required_actions))
    halo_distribution_by_rank = ()
    reductions = []
    field_solver_input = None
    broadcast_fields_by_rank = ()
    for result in results:
        if result.action.kind == "halo_exchange":
            halo_distribution_by_rank = tuple(result.output or ())
        elif result.action.kind == "reduction":
            reductions.append((_reduction_name(result.action), result.output))
        elif result.action.kind == "gather":
            field_solver_input = result.output
        elif result.action.kind == "broadcast":
            broadcast_fields_by_rank = tuple(result.output or ())
    return AppliedCommunicationContext(
        halo_distribution_by_rank=halo_distribution_by_rank,
        reductions=tuple(reductions),
        field_solver_input=field_solver_input,
        broadcast_fields_by_rank=broadcast_fields_by_rank,
    )


def _validate_required_results(
    results: tuple[CommunicationAdapterResult, ...],
    required_actions: tuple[LoweredCommunicationAction, ...],
) -> None:
    actions = tuple(result.action for result in results)
    missing = tuple(action for action in required_actions if action not in actions)
    if missing:
        raise LocalCommunicationError("missing required communication result")


def _reduction_name(action: LoweredCommunicationAction) -> str:
    operation = "sum"
    for name, value in action.payload:
        if name == "operation":
            operation = value
            break
    return f"{action.axis}:{operation}"
