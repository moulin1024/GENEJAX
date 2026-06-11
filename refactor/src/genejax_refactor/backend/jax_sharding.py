"""JAX native sharding helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from genejax_refactor.backend.types import LoweredArray
from genejax_refactor.sharding import ShardingLayout


@dataclass(frozen=True)
class JaxSingleAxisSharding:
    """JAX objects needed to shard one logical axis."""

    axis: str
    mesh: Any
    named_sharding: Any


def available_jax_device_count() -> int:
    """Return the number of devices visible to JAX."""

    import jax

    return len(jax.devices())


def build_single_axis_jax_sharding(axis_names: tuple[str, ...], *, axis: str, parts: int):
    """Build a JAX NamedSharding for one logical array axis."""

    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    devices = jax.devices()
    if len(devices) < parts:
        raise ValueError(f"JAX exposes {len(devices)} device(s), but {parts} are required")
    if axis not in axis_names:
        raise ValueError(f"axis {axis!r} is not present in axis_names")
    mesh = Mesh(np.asarray(devices[:parts]), ("rank",))
    partition = tuple("rank" if name == axis else None for name in axis_names)
    return JaxSingleAxisSharding(
        axis=axis,
        mesh=mesh,
        named_sharding=NamedSharding(mesh, PartitionSpec(*partition)),
    )


def shard_host_array(array, axis_names: tuple[str, ...], *, axis: str, parts: int):
    """Place a host array into a JAX single-axis sharding."""

    import jax

    sharding = build_single_axis_jax_sharding(axis_names, axis=axis, parts=parts)
    return jax.device_put(array, sharding.named_sharding)


def materialize_jax_array(array):
    """Materialize a JAX array back to a host NumPy array."""

    return np.asarray(array)


def lowered_jax_array(
    *,
    name: str,
    array,
    axis_names: tuple[str, ...],
    layout: ShardingLayout,
    storage: str = "backend",
) -> LoweredArray:
    """Wrap a JAX array in the backend-neutral LoweredArray contract."""

    shape = tuple(array.shape)
    return LoweredArray(
        name=name,
        storage=storage,
        axis_names=axis_names,
        global_shape=layout.global_shape(axis_names),
        local_shape=shape,
        payload=array,
        layout=layout,
    )
