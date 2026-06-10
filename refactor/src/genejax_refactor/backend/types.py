"""Backend lowering records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from genejax_refactor.sharding import ArrayStorage, ShardingLayout

BackendKind = Literal["fake", "jax"]
CommunicationActionKind = Literal["halo_exchange", "reduction", "gather"]
CommunicationStepStatus = Literal["pending", "executed", "skipped"]


@dataclass(frozen=True)
class BackendCapabilities:
    """Declare backend support before executable construction."""

    kind: BackendKind = "fake"
    supports_local_arrays: bool = True
    supports_global_arrays: bool = True
    supports_backend_arrays: bool = False
    supports_halo_exchange: bool = False
    supports_reduction: bool = False
    supports_gather: bool = False


@dataclass(frozen=True)
class LoweredArray:
    """Array payload lowered into a backend-facing record."""

    name: str
    storage: ArrayStorage
    axis_names: tuple[str, ...]
    global_shape: tuple[int, ...]
    local_shape: tuple[int, ...]
    payload: Any
    layout: ShardingLayout | None = None


@dataclass(frozen=True)
class LoweredState:
    """Dynamic state lowered for one backend execution context."""

    distribution: LoweredArray
    fields: tuple[tuple[str, LoweredArray], ...] = ()
    layout: ShardingLayout | None = None


@dataclass(frozen=True)
class LoweredCommunicationAction:
    """One backend communication action declaration."""

    kind: CommunicationActionKind
    axis: str
    payload: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class CommunicationScheduleStep:
    """One scheduled communication action."""

    index: int
    action: LoweredCommunicationAction
    status: CommunicationStepStatus = "pending"
    reason: str | None = None


@dataclass(frozen=True)
class CommunicationSchedule:
    """Ordered communication schedule for one executable stage."""

    steps: tuple[CommunicationScheduleStep, ...] = ()

    @property
    def actions(self) -> tuple[LoweredCommunicationAction, ...]:
        """Return scheduled actions in execution order."""

        return tuple(step.action for step in self.steps)


@dataclass(frozen=True)
class CommunicationTrace:
    """Trace emitted by the fake communication executor."""

    steps: tuple[CommunicationScheduleStep, ...] = ()

    @property
    def executed_count(self) -> int:
        """Number of executed communication steps."""

        return sum(1 for step in self.steps if step.status == "executed")


@dataclass(frozen=True)
class LoweredRuntimePlan:
    """Runtime plan lowered to a backend-facing contract."""

    backend: BackendKind
    capabilities: BackendCapabilities
    layout: ShardingLayout | None = None
    metadata: tuple[tuple[str, Any], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class ExecutableStage:
    """Fake executable stage boundary."""

    name: str
    lowered_plan: LoweredRuntimePlan
    lowered_state: LoweredState
    communication_actions: tuple[LoweredCommunicationAction, ...] = ()
    communication_schedule: CommunicationSchedule = field(default_factory=CommunicationSchedule)
    communication_trace: CommunicationTrace | None = None
    validated: bool = False

    def run(self, result: Any | None = None) -> Any:
        """Return an injected result or the lowered state."""

        return self.lowered_state if result is None else result
