"""JAX process collective helpers."""

from __future__ import annotations

from typing import Any

import numpy as np

from genejax_refactor.backend.errors import LocalCommunicationError


def jax_process_all_gather_axis_array(array: Any, *, axis_index: int, process_count: int = 1):
    """Gather one process-local shard into a global array along one axis."""

    if int(process_count) == 1:
        return _jnp().asarray(array)
    gathered = _process_allgather(array, tiled=False)
    return _jnp().concatenate(tuple(gathered), axis=int(axis_index))


def jax_process_reduce_sum(array: Any, *, process_count: int = 1):
    """Sum one array across all JAX processes."""

    if int(process_count) == 1:
        return _jnp().asarray(array)
    gathered = _process_allgather(array, tiled=False)
    total = _jnp().zeros_like(_jnp().asarray(gathered[0]))
    for item in gathered:
        total = total + _jnp().asarray(item)
    return total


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
    raise LocalCommunicationError("JAX process_allgather did not return per-process shards")


def _process_index() -> int:
    import jax

    return int(jax.process_index())


def _jnp():
    import jax.numpy as jnp

    return jnp
