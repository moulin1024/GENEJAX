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


def _jnp():
    import jax.numpy as jnp

    return jnp
