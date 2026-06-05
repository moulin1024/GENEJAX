"""Helpers for phi-sharded single-process and distributed execution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PHI_STATIC_RHS_HALO_WIDTH = 2


@dataclass(frozen=True)
class PhiShardRange:
    """Global phi range plus periodic local+halo window indices."""

    shard_index: int
    start: int
    stop: int
    local_size: int
    window_indices: tuple[int, ...]


def partition_phi(n_phi: int, shard_count: int, *, halo_width: int = PHI_STATIC_RHS_HALO_WIDTH) -> tuple[PhiShardRange, ...]:
    """Partition phi into contiguous shards with periodic halo window indices."""

    n_phi = int(n_phi)
    shard_count = int(shard_count)
    halo_width = int(halo_width)
    if n_phi <= 0:
        raise ValueError(f"n_phi must be positive; got {n_phi}")
    if shard_count <= 0:
        raise ValueError(f"shard_count must be positive; got {shard_count}")
    if shard_count > n_phi:
        raise ValueError(f"shard_count {shard_count} exceeds n_phi={n_phi}")
    if halo_width < 0:
        raise ValueError(f"halo_width must be non-negative; got {halo_width}")

    edges = np.linspace(0, n_phi, shard_count + 1, dtype=np.int64)
    ranges = []
    for shard_index, (start, stop) in enumerate(zip(edges[:-1], edges[1:], strict=True)):
        local_size = int(stop - start)
        if local_size <= 0:
            raise ValueError(f"empty phi shard {shard_index} for shard_count={shard_count}")
        window = phi_window_indices(n_phi, int(start), int(stop), halo_width=halo_width)
        ranges.append(
            PhiShardRange(
                shard_index=shard_index,
                start=int(start),
                stop=int(stop),
                local_size=local_size,
                window_indices=window,
            )
        )
    return tuple(ranges)


def phi_window_indices(n_phi: int, start: int, stop: int, *, halo_width: int = PHI_STATIC_RHS_HALO_WIDTH) -> tuple[int, ...]:
    """Return periodic global phi indices for ``[start, stop)`` plus halos."""

    n_phi = int(n_phi)
    start = int(start)
    stop = int(stop)
    halo_width = int(halo_width)
    if n_phi <= 0:
        raise ValueError(f"n_phi must be positive; got {n_phi}")
    if not (0 <= start < stop <= n_phi):
        raise ValueError(f"invalid phi range [{start}, {stop}) for n_phi={n_phi}")
    if halo_width < 0:
        raise ValueError(f"halo_width must be non-negative; got {halo_width}")
    return tuple(int(phi_index % n_phi) for phi_index in range(start - halo_width, stop + halo_width))
