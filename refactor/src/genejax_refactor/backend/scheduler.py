"""Schedule lowered communication actions."""

from __future__ import annotations

from genejax_refactor.backend.types import (
    CommunicationSchedule,
    CommunicationScheduleStep,
    LoweredCommunicationAction,
    LoweredRuntimePlan,
)


def schedule_communication_actions(
    actions: tuple[LoweredCommunicationAction, ...],
    *,
    lowered_plan: LoweredRuntimePlan | None = None,
) -> CommunicationSchedule:
    """Build an ordered communication schedule for one stage."""

    if _single_process(lowered_plan):
        return CommunicationSchedule()
    return CommunicationSchedule(
        tuple(
            CommunicationScheduleStep(index=index, action=action)
            for index, action in enumerate(actions)
        )
    )


def _single_process(lowered_plan: LoweredRuntimePlan | None) -> bool:
    if lowered_plan is None or lowered_plan.layout is None:
        return False
    return lowered_plan.layout.process_count == 1
