"""Backend communication adapter contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from genejax_refactor.backend.capabilities import require_action_support
from genejax_refactor.backend.types import BackendCapabilities, LoweredCommunicationAction
from genejax_refactor.sharding import ArrayStorage


@dataclass(frozen=True)
class CommunicationAdapterResult:
    """Metadata-only result of one adapter communication call."""

    action: LoweredCommunicationAction
    output: Any | None = None
    output_storage: ArrayStorage | None = None
    output_shape: tuple[int, ...] | None = None
    metadata: tuple[tuple[str, Any], ...] = ()


class CommunicationAdapter(Protocol):
    """Protocol implemented by real backend communication adapters."""

    capabilities: BackendCapabilities

    def exchange_halo(self, action: LoweredCommunicationAction) -> CommunicationAdapterResult:
        """Execute or lower one halo exchange."""

    def reduce(self, action: LoweredCommunicationAction) -> CommunicationAdapterResult:
        """Execute or lower one reduction."""

    def gather(self, action: LoweredCommunicationAction) -> CommunicationAdapterResult:
        """Execute or lower one gather."""

    def broadcast(self, action: LoweredCommunicationAction) -> CommunicationAdapterResult:
        """Execute or lower one broadcast/scatter-style return."""


@dataclass(frozen=True)
class FakeCommunicationAdapter:
    """Metadata-only adapter used before real collectives exist."""

    capabilities: BackendCapabilities = field(default_factory=BackendCapabilities)

    def execute(self, action: LoweredCommunicationAction) -> CommunicationAdapterResult:
        """Dispatch a lowered communication action."""

        if action.kind == "halo_exchange":
            return self.exchange_halo(action)
        if action.kind == "reduction":
            return self.reduce(action)
        if action.kind == "gather":
            return self.gather(action)
        require_action_support(self.capabilities, action)
        raise AssertionError("unreachable")

    def exchange_halo(self, action: LoweredCommunicationAction) -> CommunicationAdapterResult:
        """Validate halo support and return metadata."""

        require_action_support(self.capabilities, action)
        return CommunicationAdapterResult(action, metadata=(("operation", "exchange_halo"),))

    def reduce(self, action: LoweredCommunicationAction) -> CommunicationAdapterResult:
        """Validate reduction support and return metadata."""

        require_action_support(self.capabilities, action)
        return CommunicationAdapterResult(action, metadata=(("operation", "reduce"),))

    def gather(self, action: LoweredCommunicationAction) -> CommunicationAdapterResult:
        """Validate gather support and return metadata."""

        require_action_support(self.capabilities, action)
        return CommunicationAdapterResult(action, metadata=(("operation", "gather"),))

    def broadcast(self, action: LoweredCommunicationAction) -> CommunicationAdapterResult:
        """Validate gather support for return visibility."""

        require_action_support(self.capabilities, action)
        return CommunicationAdapterResult(action, metadata=(("operation", "broadcast"),))
