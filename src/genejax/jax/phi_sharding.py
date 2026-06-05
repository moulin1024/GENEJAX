"""Helpers for axis-sharded single-process and distributed execution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PHI_STATIC_RHS_HALO_WIDTH = 2


@dataclass(frozen=True)
class AxisShardRange:
    """Global axis range plus optional local+halo window indices."""

    shard_index: int
    start: int
    stop: int
    local_size: int
    window_indices: tuple[int, ...]
    axis: str = "phi"


PhiShardRange = AxisShardRange


def partition_axis(
    axis: str,
    length: int,
    shard_count: int,
    *,
    halo_width: int = 0,
    periodic: bool = False,
) -> tuple[AxisShardRange, ...]:
    """Partition one logical axis into contiguous shards.

    ``window_indices`` includes halo entries when ``halo_width`` is non-zero.
    Periodic halos wrap modulo ``length``; non-periodic halos are clipped to the
    valid axis range.
    """

    axis = str(axis)
    length = int(length)
    shard_count = int(shard_count)
    halo_width = int(halo_width)
    if not axis:
        raise ValueError("axis name must be non-empty")
    if length <= 0:
        raise ValueError(f"{axis} length must be positive; got {length}")
    if shard_count <= 0:
        raise ValueError(f"{axis} shard_count must be positive; got {shard_count}")
    if shard_count > length:
        raise ValueError(f"{axis} shard_count {shard_count} exceeds length={length}")
    if halo_width < 0:
        raise ValueError(f"{axis} halo_width must be non-negative; got {halo_width}")

    edges = np.linspace(0, length, shard_count + 1, dtype=np.int64)
    ranges = []
    for shard_index, (start, stop) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        local_size = int(stop - start)
        if local_size <= 0:
            raise ValueError(f"empty {axis} shard {shard_index} for shard_count={shard_count}")
        window = axis_window_indices(
            axis,
            length,
            int(start),
            int(stop),
            halo_width=halo_width,
            periodic=periodic,
        )
        ranges.append(
            AxisShardRange(
                axis=axis,
                shard_index=shard_index,
                start=int(start),
                stop=int(stop),
                local_size=local_size,
                window_indices=window,
            )
        )
    return tuple(ranges)


def axis_window_indices(
    axis: str,
    length: int,
    start: int,
    stop: int,
    *,
    halo_width: int = 0,
    periodic: bool = False,
) -> tuple[int, ...]:
    """Return global axis indices for ``[start, stop)`` plus optional halos."""

    axis = str(axis)
    length = int(length)
    start = int(start)
    stop = int(stop)
    halo_width = int(halo_width)
    if not axis:
        raise ValueError("axis name must be non-empty")
    if length <= 0:
        raise ValueError(f"{axis} length must be positive; got {length}")
    if not (0 <= start < stop <= length):
        raise ValueError(f"invalid {axis} range [{start}, {stop}) for length={length}")
    if halo_width < 0:
        raise ValueError(f"{axis} halo_width must be non-negative; got {halo_width}")
    first = start - halo_width
    last = stop + halo_width
    if periodic:
        return tuple(int(index % length) for index in range(first, last))
    return tuple(int(index) for index in range(max(0, first), min(length, last)))


def partition_phi(n_phi: int, shard_count: int, *, halo_width: int = PHI_STATIC_RHS_HALO_WIDTH) -> tuple[PhiShardRange, ...]:
    """Partition phi into contiguous shards with periodic halo window indices."""

    return partition_axis(
        "phi",
        n_phi,
        shard_count,
        halo_width=halo_width,
        periodic=True,
    )


def phi_window_indices(n_phi: int, start: int, stop: int, *, halo_width: int = PHI_STATIC_RHS_HALO_WIDTH) -> tuple[int, ...]:
    """Return periodic global phi indices for ``[start, stop)`` plus halos."""

    return axis_window_indices(
        "phi",
        n_phi,
        start,
        stop,
        halo_width=halo_width,
        periodic=True,
    )
