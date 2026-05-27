"""Sanity-check JAX distributed setup and global sharding.

This script does not read mesh/equilibrium files and does not write restart
data.  It initializes JAX distributed from Slurm-style environment variables,
constructs a global mesh, prints local/addressable shards, and runs a tiny
global reduction.
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import time
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mesh-shape",
        default="2,1,2,2",
        help="JAX logical mesh shape for phi,sp,vp,mu, e.g. 2,1,2,2",
    )
    parser.add_argument(
        "--global-shape",
        default="8,2,16,20,10",
        help="Dummy global array shape phi,sp,mesh,vp,mu",
    )
    parser.add_argument("--coordinator-port", type=int, default=None)
    parser.add_argument("--skip-distributed", action="store_true")
    parser.add_argument("--skip-local-sum", action="store_true")
    parser.add_argument("--skip-reduction", action="store_true")
    parser.add_argument("--print-shards", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    mesh_shape = _parse_int_tuple(args.mesh_shape, expected=4, name="mesh-shape")
    global_shape = _parse_int_tuple(args.global_shape, expected=5, name="global-shape")

    import jax

    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    distributed: dict[str, Any] | None = None
    if not args.skip_distributed:
        distributed = _initialize_jax_distributed(args.coordinator_port)

    process_index = int(jax.process_index())
    process_count = int(jax.process_count())
    local_devices = jax.local_devices()
    global_devices = jax.devices()

    print(f"[sanity] host={socket.gethostname()}", flush=True)
    print(f"[sanity] process_index={process_index} process_count={process_count}", flush=True)
    if distributed is not None:
        print(
            "[sanity] distributed="
            f"coordinator={distributed['coordinator_address']} "
            f"bind={distributed['coordinator_bind_address']} "
            f"local_device_ids={distributed['local_device_ids']}",
            flush=True,
        )
    print(f"[sanity] local_device_count={len(local_devices)} local_devices={local_devices}", flush=True)
    print(f"[sanity] global_device_count={len(global_devices)}", flush=True)
    print(f"[sanity] mesh_shape={mesh_shape} global_shape={global_shape}", flush=True)

    mesh_size = int(np.prod(mesh_shape))
    if mesh_size != len(global_devices):
        raise ValueError(f"mesh_shape product {mesh_size} != global device count {len(global_devices)}")
    for axis, dim in zip(("phi", "sp", "vp", "mu"), (0, 1, 3, 4), strict=True):
        parts = mesh_shape[("phi", "sp", "vp", "mu").index(axis)]
        if global_shape[dim] % parts != 0:
            raise ValueError(f"global {axis} size {global_shape[dim]} is not divisible by mesh axis {parts}")

    mesh = Mesh(np.asarray(global_devices).reshape(mesh_shape), ("phi", "sp", "vp", "mu"))
    sharding = NamedSharding(mesh, P("phi", "sp", None, "vp", "mu"))

    def callback(index):
        local_shape = tuple(_slice_extent(index[dim], global_shape[dim]) for dim in range(5))
        return np.full(local_shape, float(process_index + 1), dtype=np.float64)

    array = jax.make_array_from_callback(global_shape, sharding, callback)
    print(f"[sanity] array_shape={array.shape}", flush=True)
    print(f"[sanity] array_sharding={array.sharding}", flush=True)
    print(f"[sanity] addressable_shards={len(array.addressable_shards)}", flush=True)
    if args.print_shards:
        for shard in array.addressable_shards:
            print(
                f"[sanity] shard device={shard.device} index={shard.index} shape={shard.data.shape}",
                flush=True,
            )

    if args.skip_local_sum:
        print("[sanity] local_addressable_sum skipped", flush=True)
    else:
        start = time.perf_counter()
        print("[sanity] computing local_addressable_sum...", flush=True)
        local_sum = sum(float(np.asarray(shard.data).sum()) for shard in array.addressable_shards)
        print(
            f"[sanity] local_addressable_sum={local_sum:.6e} "
            f"elapsed={time.perf_counter() - start:.6f}s",
            flush=True,
        )
    if args.skip_reduction:
        print("[sanity] global_sum skipped", flush=True)
    else:
        start = time.perf_counter()
        print("[sanity] computing global_sum...", flush=True)
        global_sum = float(jnp.sum(array).block_until_ready())
        print(f"[sanity] global_sum={global_sum:.6e} elapsed={time.perf_counter() - start:.6f}s", flush=True)
    if distributed is not None:
        try:
            from jax.experimental import multihost_utils

            print("[sanity] synchronizing before distributed shutdown...", flush=True)
            multihost_utils.sync_global_devices("jax_distributed_sanity_done")
            print("[sanity] shutdown barrier complete", flush=True)
        except Exception as exc:  # pragma: no cover - shutdown diagnostics only
            print(f"[sanity] shutdown barrier failed: {exc!r}", flush=True)
        jax.distributed.shutdown()
    return 0


def _initialize_jax_distributed(port: int | None) -> dict[str, Any]:
    import jax

    config = _resolve_jax_distributed_config(port)
    jax.distributed.initialize(
        coordinator_address=config["coordinator_address"],
        coordinator_bind_address=config["coordinator_bind_address"],
        num_processes=config["num_processes"],
        process_id=config["process_id"],
        local_device_ids=config["local_device_ids"],
    )
    return config


def _resolve_jax_distributed_config(port: int | None) -> dict[str, Any]:
    selected_port = _resolve_coordinator_port(port)
    coordinator = os.environ.get("GENEJAX_JAX_COORDINATOR_ADDRESS")
    bind = os.environ.get("GENEJAX_JAX_COORDINATOR_BIND_ADDRESS")
    num_processes = _first_int_env(("GENEJAX_JAX_NUM_PROCESSES", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE"))
    process_id = _first_int_env(("GENEJAX_JAX_PROCESS_ID", "SLURM_PROCID", "OMPI_COMM_WORLD_RANK", "PMI_RANK", "PMIX_RANK"))
    if num_processes is None:
        raise ValueError("distributed sanity check requires SLURM_NTASKS or GENEJAX_JAX_NUM_PROCESSES")
    if process_id is None:
        raise ValueError("distributed sanity check requires SLURM_PROCID or GENEJAX_JAX_PROCESS_ID")
    if coordinator is None:
        host = os.environ.get("GENEJAX_JAX_COORDINATOR_HOST") or _slurm_first_hostname()
        if host is None:
            raise ValueError(
                "distributed sanity check requires SLURM_JOB_NODELIST or "
                "GENEJAX_JAX_COORDINATOR_ADDRESS/GENEJAX_JAX_COORDINATOR_HOST"
            )
        coordinator = f"{host}:{selected_port}"
    if bind is None:
        bind = coordinator
    return {
        "coordinator_address": coordinator,
        "coordinator_bind_address": bind,
        "num_processes": int(num_processes),
        "process_id": int(process_id),
        "local_device_ids": _resolve_local_device_ids(),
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
    # Do not infer from CUDA_VISIBLE_DEVICES.  Some Slurm GPU-bind/cgroup
    # setups expose a single physical GPU while CUDA_VISIBLE_DEVICES is "0" on
    # every rank; passing local_device_ids=[0] can then disagree with PJRT's
    # physical device ordinal and break NCCL collectives.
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


def _parse_int_tuple(text: str, *, expected: int, name: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in text.split(",") if item.strip())
    if len(values) != expected:
        raise ValueError(f"{name} must contain {expected} comma-separated integers")
    return values


def _slice_extent(value: slice, size: int) -> int:
    start = 0 if value.start is None else int(value.start)
    stop = size if value.stop is None else int(value.stop)
    return stop - start


if __name__ == "__main__":
    raise SystemExit(main())
