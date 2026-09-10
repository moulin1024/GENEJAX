"""JAX process topology helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class JaxProcessContext:
    """JAX process topology visible to one runtime invocation."""

    mode: str
    process_index: int
    process_count: int
    local_device_count: int
    devices: tuple[str, ...] = ()
    coordinator_address: str | None = None

    @property
    def primary_writer(self) -> bool:
        """Whether this process owns primary output writing."""

        return self.process_index == 0

    def metadata(self) -> tuple[tuple[str, Any], ...]:
        """Return JSON-friendly report metadata."""

        return (
            ("jax_mode", self.mode),
            ("jax_process_index", self.process_index),
            ("jax_process_count", self.process_count),
            ("jax_local_device_count", self.local_device_count),
            ("jax_devices", self.devices),
            ("jax_coordinator_address", self.coordinator_address),
            ("primary_writer", self.primary_writer),
        )


def current_jax_process_context(
    *,
    mode: str = "single_host",
    coordinator_address: str | None = None,
) -> JaxProcessContext:
    """Read JAX process topology without mutating distributed state."""

    import jax

    mode = str(mode).strip().lower()
    if mode not in {"single_host", "distributed"}:
        raise ValueError("jax mode must be 'single_host' or 'distributed'")
    devices = tuple(str(device) for device in jax.local_devices())
    if mode == "single_host":
        return JaxProcessContext(
            mode=mode,
            process_index=0,
            process_count=1,
            local_device_count=len(devices),
            devices=devices,
            coordinator_address=coordinator_address,
        )
    return JaxProcessContext(
        mode=mode,
        process_index=int(jax.process_index()),
        process_count=int(jax.process_count()),
        local_device_count=len(devices),
        devices=devices,
        coordinator_address=coordinator_address,
    )


def initialize_jax_distributed(
    *,
    coordinator_address: str | None = None,
    num_processes: int | None = None,
    process_id: int | None = None,
    local_device_ids: tuple[int, ...] | None = None,
) -> None:
    """Initialize before device use, with explicit values or launcher discovery."""

    import jax

    if jax.distributed.is_initialized():
        return
    kwargs: dict[str, Any] = {}
    if coordinator_address is not None:
        kwargs["coordinator_address"] = coordinator_address
    if num_processes is not None:
        kwargs["num_processes"] = int(num_processes)
    if process_id is not None:
        kwargs["process_id"] = int(process_id)
    if local_device_ids is not None:
        kwargs["local_device_ids"] = tuple(int(item) for item in local_device_ids)
    jax.distributed.initialize(**kwargs)
