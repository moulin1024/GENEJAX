"""Local data movement for prepared fake executions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from genejax_refactor.backend.adapter import CommunicationAdapterResult
from genejax_refactor.backend.errors import LocalCommunicationError
from genejax_refactor.backend.local_adapter import LocalCommunicationAdapter
from genejax_refactor.backend.types import LoweredArray, LoweredCommunicationAction
from genejax_refactor.sharding import ShardingLayout


@dataclass(frozen=True)
class LocalExecutionResult:
    """Local data movement results for prepared executions."""

    gather: CommunicationAdapterResult | None = None
    broadcast: CommunicationAdapterResult | None = None


def gather_prepared_distribution(
    prepared_executions: Sequence[object],
    *,
    adapter: LocalCommunicationAdapter | None = None,
    axis: str = "phi",
) -> CommunicationAdapterResult:
    """Gather lowered distribution arrays from prepared rank executions."""

    adapter = LocalCommunicationAdapter() if adapter is None else adapter
    action = _find_action(prepared_executions, kind="gather", axis=axis)
    return adapter.gather(action, _distribution_arrays_by_rank(prepared_executions))


def broadcast_to_prepared_ranks(
    global_array: LoweredArray,
    prepared_executions: Sequence[object],
    *,
    adapter: LocalCommunicationAdapter | None = None,
    axis: str = "phi",
) -> CommunicationAdapterResult:
    """Broadcast one global lowered array to prepared rank executions."""

    adapter = LocalCommunicationAdapter() if adapter is None else adapter
    action = _find_action(prepared_executions, kind="gather", axis=axis)
    return adapter.broadcast(action, global_array, _layouts_by_rank(prepared_executions))


def run_local_data_movement(
    prepared_executions: Sequence[object],
    *,
    adapter: LocalCommunicationAdapter | None = None,
    axis: str = "phi",
    broadcast: bool = False,
) -> LocalExecutionResult:
    """Run the local gather and optional broadcast proof path."""

    adapter = LocalCommunicationAdapter() if adapter is None else adapter
    gather = gather_prepared_distribution(prepared_executions, adapter=adapter, axis=axis)
    broadcast_result = (
        broadcast_to_prepared_ranks(gather.output, prepared_executions, adapter=adapter, axis=axis)
        if broadcast
        else None
    )
    return LocalExecutionResult(gather=gather, broadcast=broadcast_result)


def _distribution_arrays_by_rank(prepared_executions: Sequence[object]) -> dict[int, LoweredArray]:
    return {
        _rank(execution): execution.executable.lowered_state.distribution
        for execution in prepared_executions
    }


def _layouts_by_rank(prepared_executions: Sequence[object]) -> dict[int, ShardingLayout]:
    layouts = {}
    for execution in prepared_executions:
        layout = execution.executable.lowered_state.layout
        if layout is None:
            raise LocalCommunicationError("prepared execution must carry a lowered state layout")
        layouts[_rank(execution)] = layout
    return layouts


def _rank(execution: object) -> int:
    layout = execution.executable.lowered_state.layout
    if layout is None:
        raise LocalCommunicationError("prepared execution must carry a lowered state layout")
    return layout.process_index


def _find_action(
    prepared_executions: Sequence[object],
    *,
    kind: str,
    axis: str,
) -> LoweredCommunicationAction:
    actions = _matching_actions(prepared_executions, kind=kind, axis=axis)
    if not actions:
        raise LocalCommunicationError(f"no {kind} action for axis {axis!r}")
    first = actions[0]
    if any(action != first for action in actions[1:]):
        raise LocalCommunicationError("prepared executions must share the same communication action")
    return first


def _matching_actions(
    prepared_executions: Sequence[object],
    *,
    kind: str,
    axis: str,
) -> tuple[LoweredCommunicationAction, ...]:
    actions = []
    for execution in prepared_executions:
        found = False
        for action in execution.executable.communication_actions:
            if action.kind == kind and action.axis == axis:
                actions.append(action)
                found = True
                break
        if not found:
            raise LocalCommunicationError(
                f"prepared execution is missing {kind} action for axis {axis!r}"
            )
    return tuple(actions)
