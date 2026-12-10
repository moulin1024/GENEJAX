"""JAX process collective helpers."""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np

from genejax.backend.jax_collective_shapes import (
    concatenate_padded_process_shards,
    concatenate_process_shards,
    pad_axis_to_max_shard,
    sum_process_shards,
)


def jax_process_all_gather_axis_array(
    array: Any,
    *,
    axis_index: int,
    process_count: int = 1,
    global_axis_size: int | None = None,
):
    """Gather one process-local shard into a global array along one axis."""

    if int(process_count) == 1:
        return _jnp().asarray(array)
    if global_axis_size is not None:
        array = pad_axis_to_max_shard(
            array,
            axis_index=int(axis_index),
            global_axis_size=int(global_axis_size),
            process_count=int(process_count),
        )
    gathered = _process_allgather(array, tiled=False)
    if global_axis_size is not None:
        return concatenate_padded_process_shards(
            gathered,
            axis_index=int(axis_index),
            process_count=int(process_count),
            global_axis_size=int(global_axis_size),
        )
    return concatenate_process_shards(
        gathered,
        axis_index=int(axis_index),
        process_count=int(process_count),
    )


def jax_process_reduce_sum(array: Any, *, process_count: int = 1):
    """Sum one array across all JAX processes."""

    if int(process_count) == 1:
        return _jnp().asarray(array)
    gathered = _process_allgather(array, tiled=False)
    return sum_process_shards(gathered, process_count=int(process_count))


def jax_process_halo_axis_array(
    array: Any,
    *,
    axis_index: int,
    process_index: int,
    process_count: int,
    width: int,
    boundary: str = "none",
):
    """Attach halos using device-resident nearest-neighbor collective permutes.

    Only boundary slabs enter the global device mesh. The distribution stays
    process-local, including with uneven partitions. Thin shards forward one
    cell per round so a halo can span multiple ranks.
    """
    values = _jnp().asarray(array)
    width = int(width)
    if width < 0:
        raise ValueError("halo width must be non-negative")
    if boundary not in {"none", "periodic"}:
        raise ValueError("halo boundary must be 'none' or 'periodic'")
    if process_count < 1 or not 0 <= process_index < process_count:
        raise ValueError("invalid halo process topology")
    if not -values.ndim <= axis_index < values.ndim:
        raise ValueError("invalid halo axis")
    axis_index %= values.ndim
    size = int(values.shape[axis_index])
    if size == 0:
        raise ValueError("halo exchange requires nonempty shards")
    if width == 0:
        return values
    if process_count == 1:
        indices = _jnp().arange(-width, size + width)
        result = _jnp().take(values, indices % size, axis=axis_index)
        if boundary == "none":
            mask_shape = [1] * values.ndim
            mask_shape[axis_index] = size + 2 * width
            mask = ((indices >= 0) & (indices < size)).reshape(mask_shape)
            result = _jnp().where(mask, result, 0)
        return result

    # At depth d, values already has d halos on each side. The outgoing
    # planes lie d cells inward from each original edge: indices 2*d and
    # size-1 in this extended array. Thin shards forward earlier halos.
    # Every rank sends the same one-cell message shape, even for uneven sizes.
    for depth in range(width):
        first = _axis_slice(values, axis_index=axis_index, start=2 * depth, end=2 * depth + 1)
        last = _axis_slice(values, axis_index=axis_index, start=size - 1, end=size)
        left, right = _exchange_neighbor_slabs(first, last, process_count=process_count)
        if boundary == "none":
            if process_index == 0:
                left = _jnp().zeros_like(left)
            if process_index == process_count - 1:
                right = _jnp().zeros_like(right)
        values = _jnp().concatenate((left, values, right), axis=axis_index)
    return values


def _exchange_neighbor_slabs(first, last, *, process_count):
    import jax

    sharding, exchange = _neighbor_exchange(process_count)
    packet = _jnp().stack((first, last))[None, ...]
    devices = sharding.addressable_devices
    if len(devices) != 1:
        raise ValueError("halo exchange requires one participating device per process")
    packet = jax.device_put(packet, next(iter(devices)))
    global_packet = jax.make_array_from_single_device_arrays(
        (process_count, *packet.shape[1:]), sharding, [packet],
    )
    received = exchange(global_packet).addressable_shards[0].data[0]
    return received[0], received[1]


@cache
def _neighbor_exchange(process_count):
    import jax
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    if jax.process_count() != process_count:
        raise ValueError("halo process count does not match initialized JAX topology")
    devices = [next(d for d in jax.devices() if d.process_index == rank)
               for rank in range(process_count)]
    mesh = Mesh(np.asarray(devices), ("halo_rank",))
    sharding = NamedSharding(mesh, P("halo_rank"))

    def exchange(packet):
        first, last = packet[0, 0], packet[0, 1]
        left = jax.lax.ppermute(last, "halo_rank", [(r, (r + 1) % process_count) for r in range(process_count)])
        right = jax.lax.ppermute(first, "halo_rank", [(r, (r - 1) % process_count) for r in range(process_count)])
        return _jnp().stack((left, right))[None, ...]

    from genejax.backend.jax.compat import shard_map

    return sharding, jax.jit(shard_map(
        exchange, mesh=mesh, in_specs=P("halo_rank"), out_specs=P("halo_rank"), check_rep=True,
    ))


def jax_broadcast_from_primary(array: Any, *, primary: int = 0, process_count: int = 1):
    """Broadcast one value from the primary process to every JAX process."""

    if int(process_count) == 1:
        return _jnp().asarray(array)
    from jax.experimental import multihost_utils

    return multihost_utils.broadcast_one_to_all(array, is_source=_process_index() == int(primary))


def _process_allgather(array: Any, *, tiled: bool):
    from jax.experimental import multihost_utils

    gathered = multihost_utils.process_allgather(array, tiled=tiled)
    if isinstance(gathered, np.ndarray) and gathered.dtype == object:
        return tuple(gathered.tolist())
    if isinstance(gathered, (tuple, list)):
        return tuple(gathered)
    return gathered


def _process_index() -> int:
    import jax

    return int(jax.process_index())


def _axis_slice(array, *, axis_index: int, start: int, end: int):
    selectors = [slice(None)] * array.ndim
    selectors[int(axis_index)] = slice(int(start), int(end))
    return array[tuple(selectors)]


def _jnp():
    import jax.numpy as jnp

    return jnp
