from __future__ import annotations

import pytest

from genejax_refactor.backend import (
    BackendCapabilities,
    FakeCommunicationAdapter,
    FakeCommunicationExecutor,
    JaxCommunicationAdapter,
    UnsupportedCommunicationAction,
    lower_communication_plan,
    require_action_support,
    schedule_communication_actions,
    supports_action,
)
from genejax_refactor.sharding import CommunicationPlan, requires_gather, requires_halo


def test_capability_checker_supports_lowered_actions() -> None:
    action = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))[0]
    capabilities = BackendCapabilities(supports_gather=True)

    assert supports_action(capabilities, action) is True
    require_action_support(capabilities, action)


def test_capability_checker_raises_structured_error() -> None:
    action = lower_communication_plan(CommunicationPlan((requires_halo("phi", 1),)))[0]

    with pytest.raises(UnsupportedCommunicationAction, match="halo_exchange") as exc:
        require_action_support(BackendCapabilities(), action)

    assert exc.value.action is action


def test_fake_adapter_dispatches_supported_actions() -> None:
    action = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))[0]
    adapter = FakeCommunicationAdapter(BackendCapabilities(supports_gather=True))

    result = adapter.execute(action)

    assert result.action is action
    assert result.metadata == (("operation", "gather"),)


def test_fake_executor_uses_adapter_capabilities() -> None:
    action = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))[0]
    adapter = FakeCommunicationAdapter(BackendCapabilities(supports_gather=True))

    trace = FakeCommunicationExecutor(adapter=adapter).execute(schedule_communication_actions((action,)))

    assert trace.executed_count == 1


def test_jax_adapter_declares_implemented_data_movement_capabilities() -> None:
    action = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))[0]
    adapter = JaxCommunicationAdapter()

    assert supports_action(adapter.capabilities, action)
