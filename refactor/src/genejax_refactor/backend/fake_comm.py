"""Fake communication executor."""

from __future__ import annotations

from dataclasses import replace

from genejax_refactor.backend.adapter import FakeCommunicationAdapter
from genejax_refactor.backend.capabilities import supports_action
from genejax_refactor.backend.types import (
    BackendCapabilities,
    CommunicationSchedule,
    CommunicationScheduleStep,
    CommunicationTrace,
)


class FakeCommunicationExecutor:
    """Record communication execution without moving data."""

    def __init__(
        self,
        capabilities: BackendCapabilities | None = None,
        *,
        adapter: FakeCommunicationAdapter | None = None,
        allow_unsupported: bool = True,
    ) -> None:
        self.adapter = (
            adapter
            if adapter is not None
            else FakeCommunicationAdapter(BackendCapabilities() if capabilities is None else capabilities)
        )
        self.capabilities = self.adapter.capabilities
        self.allow_unsupported = allow_unsupported

    def execute(self, schedule: CommunicationSchedule) -> CommunicationTrace:
        """Return a trace for the scheduled actions."""

        return CommunicationTrace(tuple(self._execute_step(step) for step in schedule.steps))

    def _execute_step(self, step: CommunicationScheduleStep) -> CommunicationScheduleStep:
        if supports_action(self.capabilities, step.action):
            self.adapter.execute(step.action)
            return replace(step, status="executed")
        if self.allow_unsupported:
            return replace(step, status="skipped", reason="unsupported")
        raise ValueError(f"backend does not support {step.action.kind}")
