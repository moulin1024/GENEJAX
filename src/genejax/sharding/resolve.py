"""Resolve requested sharding specs into local layouts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from genejax.sharding.spec import ShardingSpec
from genejax.sharding.types import AxisPartition, ShardingLayout


@dataclass(frozen=True)
class ProcessInfo:
    """Backend-neutral local process identity."""

    process_index: int = 0
    process_count: int = 1

    def __post_init__(self) -> None:
        if self.process_count <= 0:
            raise ValueError("process_count must be positive")
        if not 0 <= self.process_index < self.process_count:
            raise ValueError("process_index must satisfy 0 <= index < process_count")


def resolve_sharding_layout(
    spec: ShardingSpec,
    axis_sizes: Mapping[str, int],
    process_info: ProcessInfo | None = None,
) -> ShardingLayout:
    """Resolve a requested single- or multi-axis Cartesian sharding spec into one local layout."""

    process_info = ProcessInfo() if process_info is None else process_info
    partitioned = _validate_supported_spec(spec, process_info)
    coords = _cartesian_coords(process_info.process_index, partitioned)
    axes = []
    for name, size in axis_sizes.items():
        axis_spec = spec.axis(name)
        if name in coords:
            coord, parts = coords[name]
            start, end = _owned_range(size, coord, parts)
        else:
            start, end = 0, size
        axes.append(
            AxisPartition(
                name=name,
                global_size=size,
                local_start=start,
                local_end=end,
                halo_width=axis_spec.halo_width,
            )
        )
    metadata = (
        (("partitioned_axes", tuple((axis.axis, axis.parts) for axis in partitioned)),)
        if len(partitioned) > 1
        else ()
    )
    return ShardingLayout(
        axes=tuple(axes),
        process_index=process_info.process_index,
        process_count=process_info.process_count,
        metadata=metadata,
    )


def _validate_supported_spec(spec: ShardingSpec, process_info: ProcessInfo):
    partitioned = tuple(axis for axis in spec.axes if axis.parts != 1)
    total_parts = math.prod(axis.parts for axis in partitioned) if partitioned else 1
    if partitioned and total_parts != process_info.process_count:
        raise ValueError(
            f"partitioned axis parts product ({total_parts}) must match process_count ({process_info.process_count})"
        )
    return partitioned


def _cartesian_coords(
    process_index: int,
    partitioned,
) -> dict[str, tuple[int, int]]:
    coords: dict[str, tuple[int, int]] = {}
    remainder = int(process_index)
    for axis in reversed(partitioned):
        remainder, coord = divmod(remainder, axis.parts)
        coords[axis.axis] = (coord, axis.parts)
    return coords


def _owned_range(global_size: int, process_index: int, process_count: int) -> tuple[int, int]:
    base = global_size // process_count
    remainder = global_size % process_count
    start = process_index * base + min(process_index, remainder)
    size = base + (1 if process_index < remainder else 0)
    return start, start + size
