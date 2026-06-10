"""JAX backend data-movement adapter."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from genejax_refactor.backend.adapter import CommunicationAdapterResult
from genejax_refactor.backend.capabilities import require_action_support
from genejax_refactor.backend.jax_data import (
    broadcast_backend_array,
    exchange_backend_halo,
    gather_backend_arrays,
    reduce_backend_arrays,
)
from genejax_refactor.backend.types import BackendCapabilities, LoweredArray
from genejax_refactor.sharding import ShardingLayout


def jax_backend_capabilities() -> BackendCapabilities:
    """Return implemented JAX backend prototype capabilities."""

    return BackendCapabilities(
        kind="jax",
        supports_local_arrays=True,
        supports_global_arrays=True,
        supports_backend_arrays=True,
        supports_halo_exchange=True,
        supports_reduction=True,
        supports_gather=True,
    )


@dataclass(frozen=True)
class JaxCommunicationAdapter:
    """Prototype JAX adapter for backend-array data movement."""

    capabilities: BackendCapabilities = field(default_factory=jax_backend_capabilities)

    def exchange_halo(self, action, arrays_by_rank) -> CommunicationAdapterResult:
        """Build clipped halo-visible arrays with JAX payloads."""

        require_action_support(self.capabilities, action)
        width = _payload_value(action, "width")
        output = exchange_backend_halo(
            arrays_by_rank,
            axis=action.axis,
            width=width,
            boundary=_payload_value(action, "boundary"),
        )
        return CommunicationAdapterResult(
            action,
            output=output,
            output_storage="backend",
            metadata=(("operation", "jax_halo_exchange"), ("width", width)),
        )

    def reduce(self, action, arrays_by_rank) -> CommunicationAdapterResult:
        """Reduce rank-local arrays over one global axis."""

        require_action_support(self.capabilities, action)
        operation = _payload_value(action, "operation")
        output = reduce_backend_arrays(arrays_by_rank, axis=action.axis, operation=operation)
        return CommunicationAdapterResult(
            action,
            output=output,
            output_storage=output.storage,
            output_shape=output.global_shape,
            metadata=(("operation", "jax_reduction"), ("reduction", operation)),
        )

    def gather(self, action, arrays_by_rank) -> CommunicationAdapterResult:
        """Gather rank-local arrays into one global JAX array."""

        require_action_support(self.capabilities, action)
        output = gather_backend_arrays(arrays_by_rank, action.axis)
        return CommunicationAdapterResult(
            action,
            output=output,
            output_storage=output.storage,
            output_shape=output.global_shape,
            metadata=(("operation", "jax_gather"),),
        )

    def broadcast(
        self,
        action,
        global_array: LoweredArray,
        layouts: Mapping[int, ShardingLayout],
    ) -> CommunicationAdapterResult:
        """Replicate one global JAX array to rank-indexed outputs."""

        require_action_support(self.capabilities, action)
        output = broadcast_backend_array(global_array, layouts)
        return CommunicationAdapterResult(
            action,
            output=output,
            output_storage="backend",
            output_shape=global_array.global_shape,
            metadata=(("operation", "jax_broadcast"),),
        )


def _payload_value(action, key: str):
    for name, value in action.payload:
        if name == key:
            return value
    return None
