"""Shape helpers for JAX process collectives."""

from __future__ import annotations

from typing import Any

from genejax_refactor.backend.errors import LocalCommunicationError


def concatenate_process_shards(gathered: Any, *, axis_index: int, process_count: int):
    """Concatenate equal-sized process shards from JAX process_allgather."""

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


def concatenate_padded_process_shards(
    gathered: Any,
    *,
    axis_index: int,
    process_count: int,
    global_axis_size: int,
):
    """Trim padded uneven shards and concatenate them along the sharded axis."""

    if isinstance(gathered, tuple):
        shards = tuple(
            _trim_padded_shard(
                item,
                process_index=index,
                axis_index=axis_index,
                process_count=process_count,
                global_axis_size=global_axis_size,
            )
            for index, item in enumerate(gathered)
        )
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


def sum_process_shards(gathered: Any, *, process_count: int):
    """Sum process shards from JAX process_allgather."""

    if isinstance(gathered, tuple):
        total = _jnp().zeros_like(_jnp().asarray(gathered[0]))
        for item in gathered:
            total = total + _jnp().asarray(item)
        return total

    values = _jnp().asarray(gathered)
    if values.ndim == 0 or int(values.shape[0]) != int(process_count):
        raise LocalCommunicationError("JAX process_allgather did not return per-process shards")
    return _jnp().sum(values, axis=0)


def pad_axis_to_max_shard(array: Any, *, axis_index: int, global_axis_size: int, process_count: int):
    """Pad an uneven local shard so process_allgather sees equal shapes."""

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
    selectors = [slice(None)] * values.ndim
    selectors[axis_index] = slice(0, end - start)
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


def _jnp():
    import jax.numpy as jnp

    return jnp
