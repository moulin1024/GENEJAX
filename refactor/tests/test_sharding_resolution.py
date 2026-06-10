from __future__ import annotations

import pytest

from genejax_refactor.sharding import (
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


def test_resolve_rejects_unsupported_multi_axis_partition() -> None:
    spec = ShardingSpec(
        axes=(
            AxisShardingSpec("phi", parts=2),
            AxisShardingSpec("mesh", parts=2),
        )
    )

    with pytest.raises(NotImplementedError, match="one partitioned axis"):
        resolve_sharding_layout(spec, {"phi": 8, "mesh": 8}, ProcessInfo(0, 2))


def test_resolve_rejects_process_metadata_mismatch() -> None:
    spec = ShardingSpec(axes=(AxisShardingSpec("phi", parts=3),))

    with pytest.raises(ValueError, match="process_count"):
        resolve_sharding_layout(spec, {"phi": 8}, ProcessInfo(0, 2))

    with pytest.raises(ValueError, match="process_index"):
        ProcessInfo(process_index=2, process_count=2)
