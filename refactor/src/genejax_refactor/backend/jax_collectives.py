"""JAX process collective helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from genejax_refactor.backend.jax_collective_shapes import (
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
    """Return one shard with neighbor boundary slabs prepended/appended.

    This exchanges only ``width`` cells at each process boundary. It is for
    stencil halos and must not be used to materialize a full distribution.
    """

    values = _jnp().asarray(array)
    width = int(width)
    if int(process_count) == 1 or width == 0:
        return values
    if width < 0:
        raise ValueError("halo width must be non-negative")
    axis_index = int(axis_index)
    if axis_index < 0:
        axis_index += values.ndim
    if int(values.shape[axis_index]) < width:
        raise ValueError("local shard size must be at least the halo width")

    left_slab = _axis_slice(values, axis_index=axis_index, start=0, end=width)
    right_slab = _axis_slice(
        values,
        axis_index=axis_index,
        start=int(values.shape[axis_index]) - width,
        end=int(values.shape[axis_index]),
    )
    left_by_rank = _rank_tuple(_process_allgather(left_slab, tiled=False), process_count=int(process_count))
    right_by_rank = _rank_tuple(_process_allgather(right_slab, tiled=False), process_count=int(process_count))
    rank = int(process_index)
    left = (
        right_by_rank[rank - 1]
        if rank > 0
        else right_by_rank[-1]
        if boundary == "periodic"
        else _jnp().zeros_like(left_slab)
    )
    right = (
        left_by_rank[rank + 1]
        if rank < int(process_count) - 1
        else left_by_rank[0]
        if boundary == "periodic"
        else _jnp().zeros_like(right_slab)
    )
    return _jnp().concatenate((_jnp().asarray(left), values, _jnp().asarray(right)), axis=axis_index)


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


def _rank_tuple(gathered: Any, *, process_count: int) -> tuple[Any, ...]:
    if isinstance(gathered, tuple):
        return gathered
    values = _jnp().asarray(gathered)
    if values.ndim == 0 or int(values.shape[0]) != int(process_count):
        raise ValueError("JAX process_allgather did not return per-process slabs")
    return tuple(values[index] for index in range(int(process_count)))


def _jnp():
    import jax.numpy as jnp

    return jnp
