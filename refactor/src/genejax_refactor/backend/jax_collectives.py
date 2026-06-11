"""JAX process collective helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from genejax_refactor.backend.errors import LocalCommunicationError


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
        array = _pad_axis_to_max_shard(array, axis_index=int(axis_index), global_axis_size=int(global_axis_size), process_count=int(process_count))
    gathered = _process_allgather(array, tiled=False)
    if global_axis_size is not None:
        return _concatenate_padded_process_shards(
            gathered,
            axis_index=int(axis_index),
            process_count=int(process_count),
            global_axis_size=int(global_axis_size),
        )
    return _concatenate_process_shards(gathered, axis_index=int(axis_index), process_count=int(process_count))


def jax_process_reduce_sum(array: Any, *, process_count: int = 1):
    """Sum one array across all JAX processes."""

    if int(process_count) == 1:
        return _jnp().asarray(array)
    gathered = _process_allgather(array, tiled=False)
    return _sum_process_shards(gathered, process_count=int(process_count))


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


def _concatenate_process_shards(gathered: Any, *, axis_index: int, process_count: int):
    if isinstance(gathered, tuple):
        return _jnp().concatenate(tuple(_jnp().asarray(item) for item in gathered), axis=axis_index)

    values = _jnp().asarray(gathered)
    if values.ndim == 0 or int(values.shape[0]) != int(process_count):
        raise LocalCommunicationError("JAX process_allgather did not return per-process shards")
    if axis_index < 0:
        axis_index += values.ndim - 1
    if not 0 <= axis_index < values.ndim - 1:
        raise LocalCommunicationError("axis_index is outside the gathered shard rank")
    values = _jnp().moveaxis(values, 0, axis_index)
    shape = list(values.shape)
    shape[axis_index] *= shape[axis_index + 1]
    del shape[axis_index + 1]
    return values.reshape(tuple(shape))


def _concatenate_padded_process_shards(
    gathered: Any,
    *,
    axis_index: int,
    process_count: int,
    global_axis_size: int,
):
    if isinstance(gathered, tuple):
        shards = tuple(_trim_padded_shard(item, process_index=index, axis_index=axis_index, process_count=process_count, global_axis_size=global_axis_size) for index, item in enumerate(gathered))
        return _jnp().concatenate(shards, axis=axis_index)

    values = _jnp().asarray(gathered)
    if values.ndim == 0 or int(values.shape[0]) != int(process_count):
        raise LocalCommunicationError("JAX process_allgather did not return per-process shards")
    shards = tuple(
        _trim_padded_shard(
            values[index],
            process_index=index,
            axis_index=axis_index,
            process_count=process_count,
            global_axis_size=global_axis_size,
        )
        for index in range(process_count)
    )
    return _jnp().concatenate(shards, axis=axis_index)


def _sum_process_shards(gathered: Any, *, process_count: int):
    if isinstance(gathered, tuple):
        total = _jnp().zeros_like(_jnp().asarray(gathered[0]))
        for item in gathered:
            total = total + _jnp().asarray(item)
        return total

    values = _jnp().asarray(gathered)
    if values.ndim == 0 or int(values.shape[0]) != int(process_count):
        raise LocalCommunicationError("JAX process_allgather did not return per-process shards")
    return _jnp().sum(values, axis=0)


def _pad_axis_to_max_shard(array: Any, *, axis_index: int, global_axis_size: int, process_count: int):
    values = _jnp().asarray(array)
    if axis_index < 0:
        axis_index += values.ndim
    if not 0 <= axis_index < values.ndim:
        raise LocalCommunicationError("axis_index is outside the shard rank")
    max_size = _max_owned_size(global_axis_size, process_count)
    local_size = int(values.shape[axis_index])
    if local_size > max_size:
        raise LocalCommunicationError("local shard is larger than the maximum owned range")
    if local_size == max_size:
        return values
    pad_width = [(0, 0)] * values.ndim
    pad_width[axis_index] = (0, max_size - local_size)
    return _jnp().pad(values, tuple(pad_width))


def _trim_padded_shard(
    array: Any,
    *,
    process_index: int,
    axis_index: int,
    process_count: int,
    global_axis_size: int,
):
    values = _jnp().asarray(array)
    if axis_index < 0:
        axis_index += values.ndim
    start, end = _owned_range(global_axis_size, process_index, process_count)
    length = end - start
    selectors = [slice(None)] * values.ndim
    selectors[axis_index] = slice(0, length)
    return values[tuple(selectors)]


def _max_owned_size(global_size: int, process_count: int) -> int:
    if process_count <= 0:
        raise LocalCommunicationError("process_count must be positive")
    base = int(global_size) // int(process_count)
    return base + (1 if int(global_size) % int(process_count) else 0)


def _owned_range(global_size: int, process_index: int, process_count: int) -> tuple[int, int]:
    base = int(global_size) // int(process_count)
    remainder = int(global_size) % int(process_count)
    start = int(process_index) * base + min(int(process_index), remainder)
    length = base + (1 if int(process_index) < remainder else 0)
    return start, start + length


def _process_index() -> int:
    import jax

    return int(jax.process_index())


def _jnp():
    import jax.numpy as jnp

    return jnp
