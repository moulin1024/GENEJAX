"""Resolve requested sharding specs into local layouts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from genejax_refactor.sharding.spec import ShardingSpec
from genejax_refactor.sharding.types import AxisPartition, ShardingLayout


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
    """Resolve a requested sharding spec into one local layout."""

    process_info = ProcessInfo() if process_info is None else process_info
    _validate_supported_spec(spec, process_info)
    partitioned_axis = _partitioned_axis_name(spec)
    axes = []
    for name, size in axis_sizes.items():
        axis_spec = spec.axis(name)
        if name == partitioned_axis:
            start, end = _owned_range(size, process_info.process_index, process_info.process_count)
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
    return ShardingLayout(
        axes=tuple(axes),
        process_index=process_info.process_index,
        process_count=process_info.process_count,
    )


def _validate_supported_spec(spec: ShardingSpec, process_info: ProcessInfo) -> None:
    partitioned = [axis for axis in spec.axes if axis.parts != 1]
    if len(partitioned) > 1:
        raise NotImplementedError("only one partitioned axis is currently supported")
    if partitioned and partitioned[0].parts != process_info.process_count:
        raise ValueError("partitioned axis parts must match process_count")


def _partitioned_axis_name(spec: ShardingSpec) -> str | None:
    for axis in spec.axes:
        if axis.parts != 1:
            return axis.axis
    return None


def _owned_range(global_size: int, process_index: int, process_count: int) -> tuple[int, int]:
    base = global_size // process_count
    remainder = global_size % process_count
    start = process_index * base + min(process_index, remainder)
    size = base + (1 if process_index < remainder else 0)
    return start, start + size
