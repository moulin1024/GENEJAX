from __future__ import annotations

import pytest

from genejax_refactor.backend import (
    BackendCapabilities,
    FakeCommunicationExecutor,
    build_executable_stage,
    lower_communication_plan,
    lower_dynamic_state,
    lower_runtime_plan,
    schedule_communication_actions,
)
from genejax_refactor.model import StaticModel
from genejax_refactor.runtime import RuntimePlan, prepare_runtime_plan
from genejax_refactor.sharding import (
    CommunicationPlan,
    requires_gather,
    requires_halo,
    requires_reduction,
)
from genejax_refactor.state import StateAllocationSpec, StateAxes, allocate_dynamic_state


def test_scheduler_preserves_lowered_action_order() -> None:
    actions = lower_communication_plan(
        CommunicationPlan(
            (
                requires_gather("phi", target="process"),
                requires_halo("phi", 1),
                requires_reduction("species"),
            )
        )
    )

    schedule = schedule_communication_actions(actions)

    assert [step.index for step in schedule.steps] == [0, 1, 2]
    assert [step.action.kind for step in schedule.steps] == [
        "gather",
        "halo_exchange",
        "reduction",
    ]
    assert schedule.actions == actions


def test_scheduler_drops_actions_for_single_process_layout() -> None:
    plan = lower_runtime_plan(
        prepare_runtime_plan(
            RuntimePlan(static_model=StaticModel(), dt=0.25),
            {"phi": 4},
        )
    )
    actions = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))

    schedule = schedule_communication_actions(actions, lowered_plan=plan)

    assert schedule.steps == ()


def test_fake_executor_records_skipped_unsupported_actions() -> None:
    actions = lower_communication_plan(
        CommunicationPlan((requires_gather("phi"), requires_reduction("species")))
    )
    schedule = schedule_communication_actions(actions)

    trace = FakeCommunicationExecutor().execute(schedule)

    assert [step.status for step in trace.steps] == ["skipped", "skipped"]
    assert [step.reason for step in trace.steps] == ["unsupported", "unsupported"]
    assert trace.executed_count == 0


def test_fake_executor_records_executed_supported_actions() -> None:
    actions = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))
    schedule = schedule_communication_actions(actions)

    trace = FakeCommunicationExecutor(
        BackendCapabilities(supports_gather=True),
    ).execute(schedule)

    assert trace.steps[0].status == "executed"
    assert trace.executed_count == 1


def test_fake_executor_can_fail_on_unsupported_action() -> None:
    actions = lower_communication_plan(CommunicationPlan((requires_halo("phi", 1),)))
    schedule = schedule_communication_actions(actions)

    with pytest.raises(ValueError, match="halo_exchange"):
        FakeCommunicationExecutor(allow_unsupported=False).execute(schedule)


def test_executable_stage_can_attach_fake_communication_trace() -> None:
    layout = prepare_runtime_plan(
        RuntimePlan(static_model=StaticModel(), dt=0.25),
        {"phi": 4},
    ).sharding_layout
    state = allocate_dynamic_state(
        layout,
        spec=StateAllocationSpec(axes=StateAxes(distribution=("phi",), fields=("phi",))),
    )
    plan = lower_runtime_plan(
        prepare_runtime_plan(RuntimePlan(static_model=StaticModel(), dt=0.25), {"phi": 4}),
        capabilities=BackendCapabilities(supports_gather=True),
    )
    actions = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))

    executable = build_executable_stage(
        "stage",
        plan,
        lower_dynamic_state(state),
        actions,
        validated=True,
        execute_fake_communication=True,
    )

    assert executable.communication_schedule.steps == ()
    assert executable.communication_trace is not None
    assert executable.communication_trace.steps == ()
