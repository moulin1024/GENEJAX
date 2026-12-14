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

    is_initialized = getattr(jax.distributed, "is_initialized", None)
    if is_initialized is None:  # JAX 0.4.34, before the public query existed
        from jax._src.distributed import global_state
        initialized = global_state.client is not None
    else:
        initialized = is_initialized()
    if initialized:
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


def initialize_jax_for_request(request):
    """Initialize distributed runs before model construction touches devices."""
    if request.distributed_backend != "jax" or request.jax_mode != "distributed":
        return
    import os
    ids = os.environ.get("GENEJAX_JAX_LOCAL_DEVICE_IDS")
    count = request.jax_process_count
    coordinator = request.jax_coordinator_address or os.environ.get("GENEJAX_COORDINATOR")
    if coordinator is None and count == "auto":
        slurm_tasks = int(os.environ.get("SLURM_NTASKS", "1"))
        ompi_size = int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1"))
        if slurm_tasks <= 1 and ompi_size <= 1:
            return
    initialize_jax_distributed(
        coordinator_address=coordinator,
        num_processes=(int(os.environ["SLURM_NTASKS"]) if count == "auto" and coordinator
                       and "SLURM_NTASKS" in os.environ else None if count == "auto" else int(count)),
        process_id=int(os.environ["SLURM_PROCID"]) if coordinator and "SLURM_PROCID" in os.environ else None,
        local_device_ids=None if ids is None else tuple(int(x) for x in ids.split(",")))
