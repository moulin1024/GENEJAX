"""Materialize runtime-sharded JAX state for host output writing."""

from __future__ import annotations

import numpy as np

from genejax.io.state import StaticContext


def materialize_runtime_state_for_output(state, context: StaticContext, *, from_jax_state):
    import jax
    import jax.numpy as jnp

    from genejax.jax.types import JaxState

    process_index = int(jax.process_index())
    if int(jax.process_count()) <= 1:
        return from_jax_state(state, context)

    materialized = JaxState(
        time=jnp.asarray(float(np.asarray(state.time)), dtype=jnp.float64),
        step_index=jnp.asarray(int(np.asarray(state.step_index)), dtype=jnp.int32),
        f=runtime_output_array(state.f),
        phi=runtime_output_array(state.phi),
        apar=runtime_output_array(state.apar),
        bpar=runtime_output_array(state.bpar),
    )
    if process_index != 0:
        return None
    return from_jax_state(materialized, context)


def runtime_output_array(value):
    if bool(getattr(value, "is_fully_addressable", True)):
        return np.asarray(value)
    from jax.experimental import multihost_utils

    return np.asarray(multihost_utils.process_allgather(value, tiled=True))


def shard_index_report(index, global_shape) -> list[list[int]]:
    return [
        list(index_bounds(item, int(global_shape[axis])))
        for axis, item in enumerate(index)
    ]


def index_bounds(item, size: int) -> tuple[int, int]:
    if isinstance(item, slice):
        start = 0 if item.start is None else int(item.start)
        stop = size if item.stop is None else int(item.stop)
        return start, stop
    value = int(item)
    return value, value + 1

