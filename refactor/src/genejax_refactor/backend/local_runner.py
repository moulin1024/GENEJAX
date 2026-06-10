"""Run local communication actions for prepared executions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from genejax_refactor.backend.adapter import CommunicationAdapterResult
from genejax_refactor.backend.application import apply_communication_results
from genejax_refactor.backend.errors import LocalCommunicationError
from genejax_refactor.backend.local_adapter import LocalCommunicationAdapter
from genejax_refactor.backend.types import LoweredArray, LoweredCommunicationAction
from genejax_refactor.sharding import AppliedCommunicationContext


@dataclass(frozen=True)
class LocalCommunicationRunResult:
    """Ordered local communication results."""

    results: tuple[CommunicationAdapterResult, ...]
    required_actions: tuple[LoweredCommunicationAction, ...] = ()

    def by_kind(self, kind: str) -> tuple[CommunicationAdapterResult, ...]:
        """Return results whose action has the requested kind."""

        return tuple(result for result in self.results if result.action.kind == kind)


def execute_local_communication_actions(
    prepared_executions: Sequence[object],
    *,
    adapter: LocalCommunicationAdapter | None = None,
) -> LocalCommunicationRunResult:
    """Execute shared communication actions over prepared rank distributions."""

    adapter = LocalCommunicationAdapter() if adapter is None else adapter
    arrays_by_rank = _distribution_arrays_by_rank(prepared_executions)
    actions = _shared_actions(prepared_executions)
    results = []
    for action in actions:
        if action.kind == "halo_exchange":
            results.append(adapter.exchange_halo(action, arrays_by_rank))
        elif action.kind == "reduction":
            results.append(adapter.reduce(action, arrays_by_rank))
        elif action.kind == "gather":
            results.append(adapter.gather(action, arrays_by_rank))
        else:
            raise LocalCommunicationError(f"unsupported local communication action {action.kind}")
    return LocalCommunicationRunResult(tuple(results), actions)


def apply_local_communication_actions(
    prepared_executions: Sequence[object],
    *,
    adapter: LocalCommunicationAdapter | None = None,
) -> AppliedCommunicationContext:
    """Execute and apply shared local communication actions."""

    run = execute_local_communication_actions(prepared_executions, adapter=adapter)
    return apply_communication_results(run.results, required_actions=run.required_actions)


def _distribution_arrays_by_rank(prepared_executions: Sequence[object]) -> dict[int, LoweredArray]:
    if not prepared_executions:
        raise LocalCommunicationError("at least one prepared execution is required")
    arrays = {}
    for execution in prepared_executions:
        lowered_state = execution.executable.lowered_state
        if lowered_state.layout is None:
            raise LocalCommunicationError("prepared execution must carry a lowered state layout")
        arrays[lowered_state.layout.process_index] = lowered_state.distribution
    return arrays


def _shared_actions(
    prepared_executions: Sequence[object],
) -> tuple[LoweredCommunicationAction, ...]:
    if not prepared_executions:
        raise LocalCommunicationError("at least one prepared execution is required")
    first = prepared_executions[0].executable.communication_actions
    for execution in prepared_executions[1:]:
        if execution.executable.communication_actions != first:
            raise LocalCommunicationError("prepared executions must share communication actions")
    return first
