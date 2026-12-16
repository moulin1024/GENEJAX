from __future__ import annotations

import pytest

from genejax.sharding import (
    AxisShardingSpec,
    ProcessInfo,
    ShardingSpec,
    resolve_sharding_layout,
    single_process_layout,
)


def test_resolve_single_process_layout_matches_single_process_helper() -> None:
    axis_sizes = {"phi": 8, "mesh": 16}
    spec = ShardingSpec(
        axes=(
            AxisShardingSpec("phi", parts=1, halo_width=1),
            AxisShardingSpec("mesh", parts=1),
        )
    )

    layout = resolve_sharding_layout(spec, axis_sizes)
    expected = single_process_layout(axis_sizes, halo_widths={"phi": 1})

    assert layout == expected


def test_resolve_two_process_even_split() -> None:
    spec = ShardingSpec(axes=(AxisShardingSpec("phi", parts=2),))

    rank0 = resolve_sharding_layout(spec, {"phi": 10, "mesh": 4}, ProcessInfo(0, 2))
    rank1 = resolve_sharding_layout(spec, {"phi": 10, "mesh": 4}, ProcessInfo(1, 2))

    assert (rank0.axis("phi").local_start, rank0.axis("phi").local_end) == (0, 5)
    assert (rank1.axis("phi").local_start, rank1.axis("phi").local_end) == (5, 10)
    assert rank0.axis("mesh").local_size == 4
    assert rank1.axis("mesh").local_size == 4


def test_resolve_two_process_uneven_split_assigns_remainder_to_low_rank() -> None:
    spec = ShardingSpec(axes=(AxisShardingSpec("phi", parts=2),))

    rank0 = resolve_sharding_layout(spec, {"phi": 11}, ProcessInfo(0, 2))
    rank1 = resolve_sharding_layout(spec, {"phi": 11}, ProcessInfo(1, 2))

    assert (rank0.axis("phi").local_start, rank0.axis("phi").local_end) == (0, 6)
    assert (rank1.axis("phi").local_start, rank1.axis("phi").local_end) == (6, 11)


def test_resolve_multi_axis_cartesian_partition() -> None:
    spec = ShardingSpec(
        axes=(
            AxisShardingSpec("phi", parts=2, halo_width=2),
            AxisShardingSpec("species", parts=2),
        )
    )
    axis_sizes = {"phi": 8, "species": 2, "mesh": 9}
    layouts = [resolve_sharding_layout(spec, axis_sizes, ProcessInfo(rank, 4)) for rank in range(4)]

    assert [(l.axis("phi").local_start, l.axis("phi").local_end) for l in layouts] == [
        (0, 4),
        (0, 4),
        (4, 8),
        (4, 8),
    ]
    assert [(l.axis("species").local_start, l.axis("species").local_end) for l in layouts] == [
        (0, 1),
        (1, 2),
        (0, 1),
        (1, 2),
    ]
    assert all(l.axis("mesh").local_size == 9 for l in layouts)
    assert dict(layouts[0].metadata)["partitioned_axes"] == (("phi", 2), ("species", 2))

    with pytest.raises(ValueError, match="process_count"):
        resolve_sharding_layout(spec, axis_sizes, ProcessInfo(0, 2))


def test_resolve_rejects_process_metadata_mismatch() -> None:
    spec = ShardingSpec(axes=(AxisShardingSpec("phi", parts=3),))

    with pytest.raises(ValueError, match="process_count"):
        resolve_sharding_layout(spec, {"phi": 8}, ProcessInfo(0, 2))

    with pytest.raises(ValueError, match="process_index"):
        ProcessInfo(process_index=2, process_count=2)
