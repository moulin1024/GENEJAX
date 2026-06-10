"""Local in-memory multi-rank communication harness."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from genejax_refactor.backend.errors import LocalCommunicationError
from genejax_refactor.backend.types import LoweredArray
from genejax_refactor.sharding import ShardingLayout


def gather_rank_arrays(
    arrays_by_rank: Mapping[int, LoweredArray],
    *,
    axis: str = "phi",
) -> LoweredArray:
    """Gather rank-local arrays into one global array along ``axis``."""

    ordered = _ordered_rank_arrays(arrays_by_rank)
    first = ordered[0]
    axis_index = _axis_index(first, axis)
    global_payload = np.empty(first.global_shape, dtype=np.asarray(first.payload).dtype)
    for lowered in ordered:
        _validate_compatible(first, lowered)
        if lowered.layout is None:
            raise LocalCommunicationError("gather inputs must carry layouts")
        partition = lowered.layout.axis(axis)
        slices = [slice(None)] * len(first.axis_names)
        slices[axis_index] = slice(partition.local_start, partition.local_end)
        global_payload[tuple(slices)] = np.asarray(lowered.payload)
    return LoweredArray(
        name=first.name,
        storage="global",
        axis_names=first.axis_names,
        global_shape=first.global_shape,
        local_shape=first.global_shape,
        payload=global_payload,
        layout=first.layout,
    )


def exchange_halo_rank_arrays(
    arrays_by_rank: Mapping[int, LoweredArray],
    *,
    axis: str = "phi",
    width: int = 0,
    boundary: str = "none",
) -> tuple[tuple[int, LoweredArray], ...]:
    """Return halo-visible rank-local arrays using clipped global ranges."""

    if boundary not in ("none", "clamped"):
        raise LocalCommunicationError("local halo exchange only supports clipped boundaries")
    if width < 0:
        raise LocalCommunicationError("halo width must be non-negative")
    gathered = gather_rank_arrays(arrays_by_rank, axis=axis)
    axis_index = _axis_index(gathered, axis)
    outputs = []
    for rank, lowered in sorted(arrays_by_rank.items()):
        if lowered.layout is None:
            raise LocalCommunicationError("halo inputs must carry layouts")
        partition = lowered.layout.axis(axis)
        halo_start = max(0, partition.local_start - width)
        halo_end = min(partition.global_size, partition.local_end + width)
        slices = [slice(None)] * len(gathered.axis_names)
        slices[axis_index] = slice(halo_start, halo_end)
        payload = np.asarray(gathered.payload)[tuple(slices)].copy()
        outputs.append(
            (
                rank,
                LoweredArray(
                    name=lowered.name,
                    storage="local",
                    axis_names=lowered.axis_names,
                    global_shape=lowered.global_shape,
                    local_shape=tuple(payload.shape),
                    payload=payload,
                    layout=lowered.layout,
                ),
            )
        )
    return tuple(outputs)


def reduce_rank_arrays(
    arrays_by_rank: Mapping[int, LoweredArray],
    *,
    axis: str = "phi",
    operation: str = "sum",
) -> LoweredArray:
    """Reduce rank-local arrays over one global axis."""

    gathered = gather_rank_arrays(arrays_by_rank, axis=axis)
    axis_index = _axis_index(gathered, axis)
    payload = np.asarray(gathered.payload)
    if operation == "sum":
        reduced_payload = np.sum(payload, axis=axis_index)
    elif operation == "max":
        reduced_payload = np.max(payload, axis=axis_index)
    elif operation == "min":
        reduced_payload = np.min(payload, axis=axis_index)
    else:
        raise LocalCommunicationError("unsupported local reduction operation")
    output_axes = tuple(name for name in gathered.axis_names if name != axis)
    output_shape = tuple(reduced_payload.shape)
    return LoweredArray(
        name=gathered.name,
        storage="global",
        axis_names=output_axes,
        global_shape=output_shape,
        local_shape=output_shape,
        payload=reduced_payload,
        layout=gathered.layout,
    )


def broadcast_global_array(
    global_array: LoweredArray,
    layouts: Mapping[int, ShardingLayout],
) -> tuple[tuple[int, LoweredArray], ...]:
    """Replicate one global array record to every rank layout."""

    _validate_rank_coverage(layouts)
    payload = np.asarray(global_array.payload)
    if tuple(payload.shape) != global_array.global_shape:
        raise LocalCommunicationError("global payload shape does not match global_shape")
    return tuple(
        (
            rank,
            LoweredArray(
                name=global_array.name,
                storage="global",
                axis_names=global_array.axis_names,
                global_shape=global_array.global_shape,
                local_shape=global_array.global_shape,
                payload=payload.copy(),
                layout=layout,
            ),
        )
        for rank, layout in sorted(layouts.items())
    )


def _ordered_rank_arrays(arrays_by_rank: Mapping[int, LoweredArray]) -> tuple[LoweredArray, ...]:
    if not arrays_by_rank:
        raise LocalCommunicationError("at least one rank array is required")
    layouts = {}
    for rank, array in arrays_by_rank.items():
        if array.layout is None:
            raise LocalCommunicationError("rank arrays must carry layouts")
        layouts[rank] = array.layout
    _validate_rank_coverage(layouts)
    return tuple(array for _, array in sorted(arrays_by_rank.items()))


def _validate_rank_coverage(layouts: Mapping[int, ShardingLayout]) -> None:
    process_counts = {layout.process_count for layout in layouts.values()}
    if len(process_counts) != 1:
        raise LocalCommunicationError("rank layouts must share one process_count")
    process_count = process_counts.pop()
    expected = set(range(process_count))
    if set(layouts) != expected:
        raise LocalCommunicationError("rank coverage must include every process index")
    for rank, layout in layouts.items():
        if rank != layout.process_index:
            raise LocalCommunicationError("rank key must match layout process_index")


def _axis_index(array: LoweredArray, axis: str) -> int:
    try:
        return array.axis_names.index(axis)
    except ValueError as exc:
        raise LocalCommunicationError(f"array does not contain axis {axis!r}") from exc


def _validate_compatible(reference: LoweredArray, candidate: LoweredArray) -> None:
    if candidate.storage != "local":
        raise LocalCommunicationError("gather inputs must use local storage")
    if candidate.axis_names != reference.axis_names:
        raise LocalCommunicationError("rank arrays must share axis names")
    if candidate.global_shape != reference.global_shape:
        raise LocalCommunicationError("rank arrays must share global shape")
    if tuple(np.asarray(candidate.payload).shape) != candidate.local_shape:
        raise LocalCommunicationError("rank payload shape must match local_shape")
    if candidate.layout is None or reference.layout is None:
        raise LocalCommunicationError("rank arrays must carry layouts")
    if candidate.layout.process_count != reference.layout.process_count:
        raise LocalCommunicationError("rank arrays must share process_count")
