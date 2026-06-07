"""JAX distributed helpers for phi-sharded runtime experiments."""

from __future__ import annotations

import os
import socket
import subprocess
from dataclasses import dataclass
from typing import Any

import numpy as np

from .phi_sharding import PhiShardRange, phi_window_indices
from .sharding import RuntimeShardingConfig, field_partition_spec, kinetic_f_partition_spec
from .types import JaxState


@dataclass(frozen=True)
class JaxDistributedConfig:
    coordinator_address: str
    coordinator_bind_address: str
    num_processes: int
    process_id: int
    local_device_ids: tuple[int, ...] | None


def initialize_jax_distributed_from_environment(*, coordinator_port: int | None = None) -> JaxDistributedConfig:
    """Initialize JAX distributed using GeneJAX/Slurm-style environment variables."""

    import jax

    config = resolve_jax_distributed_config(coordinator_port=coordinator_port)
    jax.distributed.initialize(
        coordinator_address=config.coordinator_address,
        coordinator_bind_address=config.coordinator_bind_address,
        num_processes=config.num_processes,
        process_id=config.process_id,
        local_device_ids=None if config.local_device_ids is None else list(config.local_device_ids),
    )
    return config


def shutdown_jax_distributed(*, barrier_name: str = "genejax_jax_distributed_done") -> None:
    """Synchronize all hosts when possible, then shut down JAX distributed."""

    import jax

    try:
        from jax.experimental import multihost_utils

        multihost_utils.sync_global_devices(barrier_name)
    finally:
        jax.distributed.shutdown()


def resolve_jax_distributed_config(*, coordinator_port: int | None = None) -> JaxDistributedConfig:
    selected_port = _resolve_coordinator_port(coordinator_port)
    coordinator = os.environ.get("GENEJAX_JAX_COORDINATOR_ADDRESS")
    bind = os.environ.get("GENEJAX_JAX_COORDINATOR_BIND_ADDRESS")
    num_processes = _first_int_env(
        ("GENEJAX_JAX_NUM_PROCESSES", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE")
    )
    process_id = _first_int_env(
        ("GENEJAX_JAX_PROCESS_ID", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK")
    )
    if num_processes is None:
        raise ValueError("JAX distributed requires SLURM_NTASKS or GENEJAX_JAX_NUM_PROCESSES")
    if process_id is None:
        raise ValueError("JAX distributed requires SLURM_PROCID or GENEJAX_JAX_PROCESS_ID")
    if coordinator is None:
        host = os.environ.get("GENEJAX_JAX_COORDINATOR_HOST") or _slurm_first_hostname()
        if host is None:
            raise ValueError(
                "JAX distributed requires SLURM_JOB_NODELIST or "
                "GENEJAX_JAX_COORDINATOR_ADDRESS/GENEJAX_JAX_COORDINATOR_HOST"
            )
        coordinator = f"{host}:{selected_port}"
    if bind is None:
        bind = coordinator
    local_device_ids = _resolve_local_device_ids()
    return JaxDistributedConfig(
        coordinator_address=str(coordinator),
        coordinator_bind_address=str(bind),
        num_processes=int(num_processes),
        process_id=int(process_id),
        local_device_ids=None if local_device_ids is None else tuple(local_device_ids),
    )


def make_runtime_mesh(config: RuntimeShardingConfig):
    """Create a JAX mesh for the canonical runtime sharding config.

    The public runtime layout has four kinetic axes.  ``phi``, ``sp``, ``vp``,
    and ``mu`` are implemented for the JAX sharded runtime.
    """

    import jax
    from jax.sharding import Mesh

    config.require_supported_runtime()
    devices = jax.devices()
    phi_partitions = int(config.phi)
    sp_partitions = int(config.sp)
    vp_partitions = int(config.vp)
    mu_partitions = int(config.mu)
    size = int(config.phi) * int(config.sp) * int(config.vp) * int(config.mu)
    if phi_partitions <= 0:
        raise ValueError(f"phi_partitions must be positive; got {phi_partitions}")
    if sp_partitions <= 0:
        raise ValueError(f"sp_partitions must be positive; got {sp_partitions}")
    if vp_partitions <= 0:
        raise ValueError(f"vp_partitions must be positive; got {vp_partitions}")
    if mu_partitions <= 0:
        raise ValueError(f"mu_partitions must be positive; got {mu_partitions}")
    if len(devices) < size:
        raise ValueError(f"runtime mesh needs {size} devices, got {len(devices)}")
    selected = np.asarray(devices[:size], dtype=object)
    return Mesh(
        selected.reshape((phi_partitions, sp_partitions, vp_partitions, mu_partitions)),
        ("phi", "sp", "vp", "mu"),
    )


def make_phi_mesh(*, phi_partitions: int | None = None):
    """Create a one-axis JAX mesh for legacy phi-only sharding."""

    import jax
    from jax.sharding import Mesh

    devices = jax.devices()
    if phi_partitions is None:
        phi_partitions = len(devices)
    phi_partitions = int(phi_partitions)
    if phi_partitions <= 0:
        raise ValueError(f"phi_partitions must be positive; got {phi_partitions}")
    if len(devices) < phi_partitions:
        raise ValueError(f"phi mesh needs {phi_partitions} devices, got {len(devices)}")
    selected = np.asarray(devices[:phi_partitions], dtype=object)
    return Mesh(selected.reshape((phi_partitions,)), ("phi",))


def runtime_shardings(mesh, config: RuntimeShardingConfig | None = None) -> dict[str, Any]:
    """Return NamedSharding objects for canonical runtime state arrays."""

    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    if config is not None:
        config.require_supported_runtime()
    axis_names = tuple(str(axis) for axis in getattr(mesh, "axis_names", ()))
    if {"sp", "vp", "mu"}.issubset(axis_names):
        f_spec = kinetic_f_partition_spec()
    else:
        f_spec = P("phi", None, None, None, None)
    return {
        "f": NamedSharding(mesh, f_spec),
        "field": NamedSharding(mesh, field_partition_spec()),
    }


def phi_runtime_shardings(mesh) -> dict[str, Any]:
    """Return NamedSharding objects for phi-sharded runtime state arrays."""

    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    return {
        "f": NamedSharding(mesh, P("phi", None, None, None, None)),
        "field": NamedSharding(mesh, P("phi", None)),
    }


def device_put_phi_sharded_state(state: JaxState, mesh) -> JaxState:
    """Place full host/device state onto a phi-sharded global JAX mesh."""

    import jax

    shardings = phi_runtime_shardings(mesh)
    return JaxState(
        time=state.time,
        step_index=state.step_index,
        f=jax.device_put(state.f, shardings["f"]),
        phi=jax.device_put(state.phi, shardings["field"]),
        apar=jax.device_put(state.apar, shardings["field"]),
        bpar=jax.device_put(state.bpar, shardings["field"]),
    )


def device_put_sharded_state(
    state: JaxState,
    mesh,
    config: RuntimeShardingConfig,
) -> JaxState:
    """Place full host/device state onto a runtime-sharded global JAX mesh."""

    import jax

    shardings = runtime_shardings(mesh, config)
    return JaxState(
        time=state.time,
        step_index=state.step_index,
        f=jax.device_put(state.f, shardings["f"]),
        phi=jax.device_put(state.phi, shardings["field"]),
        apar=jax.device_put(state.apar, shardings["field"]),
        bpar=jax.device_put(state.bpar, shardings["field"]),
    )


def addressable_phi_shards(array) -> tuple[PhiShardRange, ...]:
    """Return unique addressable phi ranges for a phi-sharded global array."""

    n_phi = int(array.shape[0])
    seen: set[tuple[int, int]] = set()
    ranges = []
    for shard in array.addressable_shards:
        phi_slice = shard.index[0]
        if not isinstance(phi_slice, slice):
            raise ValueError(f"expected phi slice in shard index, got {shard.index!r}")
        start = 0 if phi_slice.start is None else int(phi_slice.start)
        stop = n_phi if phi_slice.stop is None else int(phi_slice.stop)
        key = (start, stop)
        if key in seen:
            continue
        seen.add(key)
        ranges.append(
            PhiShardRange(
                shard_index=len(ranges),
                start=start,
                stop=stop,
                local_size=stop - start,
                window_indices=phi_window_indices(n_phi, start, stop),
            )
        )
    ranges.sort(key=lambda item: item.start)
    return tuple(ranges)


def validate_phi_sharding_ready(state: JaxState, *, phi_partitions: int) -> None:
    """Validate state shape constraints required by current phi-only sharding."""

    n_phi = int(state.f.shape[0])
    phi_partitions = int(phi_partitions)
    if phi_partitions <= 0:
        raise ValueError(f"phi_partitions must be positive; got {phi_partitions}")
    if n_phi % phi_partitions != 0:
        raise ValueError(
            f"current JAX distributed phi sharding requires n_phi divisible by phi_partitions; "
            f"got n_phi={n_phi}, phi_partitions={phi_partitions}"
        )
    if tuple(state.phi.shape) != (n_phi, int(state.f.shape[2])):
        raise ValueError(f"phi field shape {tuple(state.phi.shape)} does not match f phi/mesh axes")
    if state.f.ndim != 5:
        raise ValueError(f"f must have shape (phi, species, mesh, vp, mu); got {tuple(state.f.shape)}")


def validate_runtime_sharding_ready(state: JaxState, config: RuntimeShardingConfig) -> None:
    """Validate state shape constraints for the currently supported runtime layout."""

    config.require_supported_runtime()
    n_sp = int(state.f.shape[1])
    n_vp = int(state.f.shape[-2])
    n_mu = int(state.f.shape[-1])
    sp_partitions = int(config.sp)
    vp_partitions = int(config.vp)
    mu_partitions = int(config.mu)
    if sp_partitions <= 0:
        raise ValueError(f"sp_partitions must be positive; got {sp_partitions}")
    if n_sp % sp_partitions != 0:
        raise ValueError(
            f"current JAX distributed sp sharding requires n_sp divisible by sp_partitions; "
            f"got n_sp={n_sp}, sp_partitions={sp_partitions}"
        )
    if vp_partitions <= 0:
        raise ValueError(f"vp_partitions must be positive; got {vp_partitions}")
    if n_vp % vp_partitions != 0:
        raise ValueError(
            f"current JAX distributed vp sharding requires n_vp divisible by vp_partitions; "
            f"got n_vp={n_vp}, vp_partitions={vp_partitions}"
        )
    if mu_partitions <= 0:
        raise ValueError(f"mu_partitions must be positive; got {mu_partitions}")
    if n_mu % mu_partitions != 0:
        raise ValueError(
            f"current JAX distributed mu sharding requires n_mu divisible by mu_partitions; "
            f"got n_mu={n_mu}, mu_partitions={mu_partitions}"
        )
    validate_phi_sharding_ready(state, phi_partitions=int(config.phi))


def process_summary() -> dict[str, Any]:
    """Return compact process/device metadata for reports."""

    import jax

    return {
        "host": socket.gethostname(),
        "process_index": int(jax.process_index()),
        "process_count": int(jax.process_count()),
        "local_devices": [str(device) for device in jax.local_devices()],
        "global_devices": [str(device) for device in jax.devices()],
    }


def _resolve_coordinator_port(port: int | None) -> int:
    if port is not None:
        return int(port)
    explicit = os.environ.get("GENEJAX_JAX_COORDINATOR_PORT")
    if explicit:
        return int(explicit)
    slurm_job_id = os.environ.get("SLURM_JOB_ID")
    if slurm_job_id:
        try:
            return 20000 + (int(slurm_job_id) % 20000)
        except ValueError:
            pass
    return 28991


def _resolve_local_device_ids() -> list[int] | None:
    explicit = os.environ.get("GENEJAX_JAX_LOCAL_DEVICE_IDS")
    if explicit:
        return [int(item) for item in explicit.split(",") if item.strip()]
    return None


def _slurm_first_hostname() -> str | None:
    nodelist = os.environ.get("SLURM_JOB_NODELIST")
    if not nodelist:
        return None
    try:
        result = subprocess.run(
            ["scontrol", "show", "hostnames", nodelist],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return nodelist
    if result.returncode != 0:
        return nodelist
    for line in result.stdout.splitlines():
        host = line.strip()
        if host:
            return host
    return nodelist


def _first_int_env(keys: tuple[str, ...]) -> int | None:
    for key in keys:
        value = os.environ.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except ValueError:
            continue
    return None
