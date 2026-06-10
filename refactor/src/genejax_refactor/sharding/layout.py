"""Helpers for constructing backend-neutral sharding layouts."""

from __future__ import annotations

from collections.abc import Mapping

from genejax_refactor.sharding.types import (
    AxisPartition,
    ShardedArraySpec,
    ShardingLayout,
)


def single_process_layout(
    axis_sizes: Mapping[str, int],
    *,
    halo_widths: Mapping[str, int] | None = None,
) -> ShardingLayout:
    """Build a one-process layout that still uses explicit sharding records."""

    halo_widths = halo_widths or {}
    axes = tuple(
        AxisPartition(
            name=name,
            global_size=size,
            local_start=0,
            local_end=size,
            halo_width=halo_widths.get(name, 0),
        )
        for name, size in axis_sizes.items()
    )
    return ShardingLayout(axes=axes, process_index=0, process_count=1)


def make_sharded_array_spec(
    name: str,
    axis_names: tuple[str, ...],
    layout: ShardingLayout,
) -> ShardedArraySpec:
    """Build an array shape spec from a resolved layout."""

    return ShardedArraySpec(
        name=name,
        axis_names=axis_names,
        global_shape=layout.global_shape(axis_names),
        local_shape=layout.local_shape(axis_names),
    )
