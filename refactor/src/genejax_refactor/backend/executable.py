"""Build fake executable stage records."""

from __future__ import annotations

from genejax_refactor.backend.fake_comm import FakeCommunicationExecutor
from genejax_refactor.backend.scheduler import schedule_communication_actions
from genejax_refactor.backend.types import (
    BackendCapabilities,
    CommunicationTrace,
    ExecutableStage,
    LoweredCommunicationAction,
    LoweredRuntimePlan,
    LoweredState,
)


def build_executable_stage(
    name: str,
    lowered_plan: LoweredRuntimePlan,
    lowered_state: LoweredState,
    communication_actions: tuple[LoweredCommunicationAction, ...] = (),
    *,
    validated: bool = False,
    allow_pending_communication: bool = True,
    execute_fake_communication: bool = False,
) -> ExecutableStage:
    """Build a fake executable stage after validation and lowering."""

    if not validated:
        raise ValueError("stage inputs must be validated before executable construction")
    if not allow_pending_communication:
        _validate_capabilities(lowered_plan.capabilities, communication_actions)
    schedule = schedule_communication_actions(
        communication_actions,
        lowered_plan=lowered_plan,
    )
    trace = _fake_trace(lowered_plan, schedule, execute_fake_communication)
    return ExecutableStage(
        name=name,
        lowered_plan=lowered_plan,
        lowered_state=lowered_state,
        communication_actions=communication_actions,
        communication_schedule=schedule,
        communication_trace=trace,
        validated=validated,
    )


def _fake_trace(
    lowered_plan: LoweredRuntimePlan,
    schedule,
    execute_fake_communication: bool,
) -> CommunicationTrace | None:
    if not execute_fake_communication:
        return None
    return FakeCommunicationExecutor(lowered_plan.capabilities).execute(schedule)


def _validate_capabilities(
    capabilities: BackendCapabilities,
    actions: tuple[LoweredCommunicationAction, ...],
) -> None:
    for action in actions:
        if action.kind == "halo_exchange" and not capabilities.supports_halo_exchange:
            raise ValueError("backend does not support halo exchange")
        if action.kind == "reduction" and not capabilities.supports_reduction:
            raise ValueError("backend does not support reductions")
        if action.kind == "gather" and not capabilities.supports_gather:
            raise ValueError("backend does not support gather")
