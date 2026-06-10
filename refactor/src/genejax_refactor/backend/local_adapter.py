"""Local in-memory communication adapter."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from genejax_refactor.backend.adapter import CommunicationAdapterResult
from genejax_refactor.backend.capabilities import require_action_support
from genejax_refactor.backend.local_harness import (
    broadcast_global_array,
    exchange_halo_rank_arrays,
    gather_rank_arrays,
    reduce_rank_arrays,
)
from genejax_refactor.backend.types import (
    BackendCapabilities,
    LoweredArray,
    LoweredCommunicationAction,
)
from genejax_refactor.sharding import ShardingLayout


def local_backend_capabilities() -> BackendCapabilities:
    """Return capabilities for the local in-memory adapter."""

    return BackendCapabilities(
        kind="fake",
        supports_local_arrays=True,
        supports_global_arrays=True,
        supports_backend_arrays=False,
        supports_halo_exchange=True,
        supports_reduction=True,
        supports_gather=True,
    )


@dataclass(frozen=True)
class LocalCommunicationAdapter:
    """Perform local in-memory data movement for communication prototypes."""

    capabilities: BackendCapabilities = field(default_factory=local_backend_capabilities)

    def gather(
        self,
        action: LoweredCommunicationAction,
        arrays_by_rank: Mapping[int, LoweredArray],
    ) -> CommunicationAdapterResult:
        """Gather rank-local arrays into one global array."""

        require_action_support(self.capabilities, action)
        output = gather_rank_arrays(arrays_by_rank, axis=action.axis)
        return CommunicationAdapterResult(
            action=action,
            output=output,
            output_storage=output.storage,
            output_shape=output.global_shape,
            metadata=(("operation", "local_gather"),),
        )

    def broadcast(
        self,
        action: LoweredCommunicationAction,
        global_array: LoweredArray,
        layouts: Mapping[int, ShardingLayout],
    ) -> CommunicationAdapterResult:
        """Replicate one global array to every rank."""

        require_action_support(self.capabilities, action)
        output = broadcast_global_array(global_array, layouts)
        return CommunicationAdapterResult(
            action=action,
            output=output,
            output_storage="global",
            output_shape=global_array.global_shape,
            metadata=(("operation", "local_broadcast"),),
        )

    def exchange_halo(
        self,
        action: LoweredCommunicationAction,
        arrays_by_rank: Mapping[int, LoweredArray],
    ) -> CommunicationAdapterResult:
        """Build halo-visible local arrays from rank-local arrays."""

        require_action_support(self.capabilities, action)
        output = exchange_halo_rank_arrays(
            arrays_by_rank,
            axis=action.axis,
            width=_payload_value(action, "width"),
            boundary=_payload_value(action, "boundary"),
        )
        return CommunicationAdapterResult(
            action=action,
            output=output,
            output_storage="local",
            metadata=(
                ("operation", "local_halo_exchange"),
                ("width", _payload_value(action, "width")),
            ),
        )

    def reduce(
        self,
        action: LoweredCommunicationAction,
        arrays_by_rank: Mapping[int, LoweredArray],
    ) -> CommunicationAdapterResult:
        """Reduce rank-local arrays over the requested global axis."""

        require_action_support(self.capabilities, action)
        operation = _payload_value(action, "operation")
        output = reduce_rank_arrays(arrays_by_rank, axis=action.axis, operation=operation)
        return CommunicationAdapterResult(
            action=action,
            output=output,
            output_storage=output.storage,
            output_shape=output.global_shape,
            metadata=(
                ("operation", "local_reduction"),
                ("reduction", operation),
            ),
        )


def _payload_value(action: LoweredCommunicationAction, key: str):
    for name, value in action.payload:
        if name == key:
            return value
    return None
