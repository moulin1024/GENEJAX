"""JAX array data-movement primitives."""

from __future__ import annotations

from collections.abc import Mapping

from genejax_refactor.backend.errors import LocalCommunicationError
from genejax_refactor.backend.types import LoweredArray
from genejax_refactor.sharding import ShardingLayout


def gather_backend_arrays(arrays_by_rank: Mapping[int, LoweredArray], axis: str) -> LoweredArray:
    """Gather rank-local/backend arrays into one JAX backend array."""

    jnp = _jax()
    ordered = tuple(array for _, array in _rank_items(arrays_by_rank))
    first = ordered[0]
    _validate_contiguous_axis(ordered, axis)
    payloads = tuple(jnp.asarray(array.payload) for array in ordered)
    payload = jnp.concatenate(payloads, axis=_axis_index(first, axis))
    return LoweredArray(
        first.name,
        "backend",
        first.axis_names,
        first.global_shape,
        first.global_shape,
        payload,
        first.layout,
    )


def exchange_backend_halo(
    arrays_by_rank: Mapping[int, LoweredArray],
    *,
    axis: str,
    width: int,
    boundary: str,
) -> tuple[tuple[int, LoweredArray], ...]:
    """Build clipped halo-visible JAX backend arrays."""

    if boundary not in ("none", "clamped"):
        raise LocalCommunicationError("jax halo exchange only supports clipped boundaries")
    if width < 0:
        raise LocalCommunicationError("halo width must be non-negative")
    gathered = gather_backend_arrays(arrays_by_rank, axis)
    axis_index = _axis_index(gathered, axis)
    output = []
    for rank, lowered in _rank_items(arrays_by_rank):
        partition = _layout(lowered).axis(axis)
        start = max(0, partition.local_start - width)
        end = min(partition.global_size, partition.local_end + width)
        output.append((rank, _replace_payload(lowered, _slice_axis(gathered.payload, axis_index, start, end))))
    return tuple(output)


def reduce_backend_arrays(
    arrays_by_rank: Mapping[int, LoweredArray],
    *,
    axis: str,
    operation: str,
) -> LoweredArray:
    """Reduce rank-local/backend arrays over one global axis."""

    jnp = _jax()
    gathered = gather_backend_arrays(arrays_by_rank, axis)
    axis_index = _axis_index(gathered, axis)
    if operation == "sum":
        payload = jnp.sum(gathered.payload, axis=axis_index)
    elif operation == "max":
        payload = jnp.max(gathered.payload, axis=axis_index)
    elif operation == "min":
        payload = jnp.min(gathered.payload, axis=axis_index)
    else:
        raise LocalCommunicationError("unsupported jax reduction operation")
    shape = tuple(payload.shape)
    return LoweredArray(
        gathered.name,
        "backend",
        tuple(name for name in gathered.axis_names if name != axis),
        shape,
        shape,
        payload,
        gathered.layout,
    )


def broadcast_backend_array(
    global_array: LoweredArray,
    layouts: Mapping[int, ShardingLayout],
) -> tuple[tuple[int, LoweredArray], ...]:
    """Replicate one global/backend array to rank-indexed JAX backend outputs."""

    _validate_rank_coverage(layouts)
    payload = _jax().asarray(global_array.payload)
    if tuple(payload.shape) != global_array.global_shape:
        raise LocalCommunicationError("global payload shape does not match global_shape")
    return tuple(
        (
            rank,
            LoweredArray(
                global_array.name,
                "backend",
                global_array.axis_names,
                global_array.global_shape,
                global_array.global_shape,
                payload,
                layout,
            ),
        )
        for rank, layout in sorted(layouts.items())
    )


def _jax():
    import jax.numpy as jnp

    return jnp


def _rank_items(arrays_by_rank: Mapping[int, LoweredArray]):
    if not arrays_by_rank:
        raise LocalCommunicationError("at least one rank array is required")
    layouts = {rank: _layout(array) for rank, array in arrays_by_rank.items()}
    _validate_rank_coverage(layouts)
    return tuple(sorted(arrays_by_rank.items()))


def _validate_rank_coverage(layouts: Mapping[int, ShardingLayout]) -> None:
    process_counts = {layout.process_count for layout in layouts.values()}
    if len(process_counts) != 1:
        raise LocalCommunicationError("rank layouts must share one process_count")
    process_count = process_counts.pop()
    if set(layouts) != set(range(process_count)):
        raise LocalCommunicationError("rank coverage must include every process index")
    for rank, layout in layouts.items():
        if rank != layout.process_index:
            raise LocalCommunicationError("rank key must match layout process_index")


def _validate_contiguous_axis(arrays: tuple[LoweredArray, ...], axis: str) -> None:
    first = arrays[0]
    cursor = 0
    for array in arrays:
        _validate_compatible(first, array)
        partition = _layout(array).axis(axis)
        if partition.local_start != cursor:
            raise LocalCommunicationError("rank partitions must be contiguous")
        cursor = partition.local_end
    if cursor != _layout(first).axis(axis).global_size:
        raise LocalCommunicationError("rank partitions must cover the global axis")


def _validate_compatible(reference: LoweredArray, candidate: LoweredArray) -> None:
    if candidate.storage not in ("backend", "local"):
        raise LocalCommunicationError("jax gather inputs must use backend or local storage")
    if candidate.axis_names != reference.axis_names:
        raise LocalCommunicationError("rank arrays must share axis names")
    if candidate.global_shape != reference.global_shape:
        raise LocalCommunicationError("rank arrays must share global shape")
    if tuple(_jax().asarray(candidate.payload).shape) != candidate.local_shape:
        raise LocalCommunicationError("rank payload shape must match local_shape")
    if _layout(candidate).process_count != _layout(reference).process_count:
        raise LocalCommunicationError("rank arrays must share process_count")


def _axis_index(array: LoweredArray, axis: str) -> int:
    try:
        return array.axis_names.index(axis)
    except ValueError as exc:
        raise LocalCommunicationError(f"array does not contain axis {axis!r}") from exc


def _layout(array: LoweredArray) -> ShardingLayout:
    if array.layout is None:
        raise LocalCommunicationError("rank arrays must carry layouts")
    return array.layout


def _slice_axis(payload, axis_index: int, start: int, end: int):
    slices = [slice(None)] * len(payload.shape)
    slices[axis_index] = slice(start, end)
    return payload[tuple(slices)]


def _replace_payload(array: LoweredArray, payload) -> LoweredArray:
    return LoweredArray(
        array.name,
        "backend",
        array.axis_names,
        array.global_shape,
        tuple(payload.shape),
        payload,
        array.layout,
    )
