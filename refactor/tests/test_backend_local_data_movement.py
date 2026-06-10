from __future__ import annotations

import numpy as np
import pytest

from genejax_refactor.backend import (
    LocalCommunicationAdapter,
    LocalCommunicationError,
    broadcast_global_array,
    exchange_halo_rank_arrays,
    gather_rank_arrays,
    lower_communication_plan,
    reduce_rank_arrays,
)
from genejax_refactor.backend.types import LoweredArray
from genejax_refactor.sharding import (
    AxisPartition,
    CommunicationPlan,
    ShardingLayout,
    requires_gather,
    requires_halo,
    requires_reduction,
)


def test_local_harness_gathers_even_phi_split() -> None:
    arrays = {
        0: _rank_array(0, 2, 8, 0, 4, np.arange(4)),
        1: _rank_array(1, 2, 8, 4, 8, np.arange(4, 8)),
    }

    gathered = gather_rank_arrays(arrays)

    assert gathered.storage == "global"
    assert gathered.global_shape == (8,)
    np.testing.assert_array_equal(gathered.payload, np.arange(8))


def test_local_harness_gathers_uneven_phi_split() -> None:
    arrays = {
        0: _rank_array(0, 2, 11, 0, 6, np.arange(6)),
        1: _rank_array(1, 2, 11, 6, 11, np.arange(6, 11)),
    }

    gathered = gather_rank_arrays(arrays)

    assert gathered.global_shape == (11,)
    np.testing.assert_array_equal(gathered.payload, np.arange(11))


def test_local_adapter_gather_returns_result_metadata() -> None:
    action = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))[0]
    arrays = {
        0: _rank_array(0, 2, 8, 0, 4, np.arange(4)),
        1: _rank_array(1, 2, 8, 4, 8, np.arange(4, 8)),
    }

    result = LocalCommunicationAdapter().gather(action, arrays)

    assert result.output_storage == "global"
    assert result.output_shape == (8,)
    assert result.metadata == (("operation", "local_gather"),)
    np.testing.assert_array_equal(result.output.payload, np.arange(8))


def test_local_harness_broadcasts_global_array_to_all_ranks() -> None:
    layouts = {
        0: _layout(0, 2, 8, 0, 4),
        1: _layout(1, 2, 8, 4, 8),
    }
    global_array = LoweredArray(
        name="phi",
        storage="global",
        axis_names=("phi",),
        global_shape=(8,),
        local_shape=(8,),
        payload=np.arange(8),
    )

    outputs = broadcast_global_array(global_array, layouts)

    assert [rank for rank, _ in outputs] == [0, 1]
    for _, output in outputs:
        assert output.storage == "global"
        assert output.global_shape == (8,)
        np.testing.assert_array_equal(output.payload, np.arange(8))


def test_local_adapter_broadcast_returns_rank_indexed_outputs() -> None:
    action = lower_communication_plan(CommunicationPlan((requires_gather("phi", target="all"),)))[0]
    layouts = {
        0: _layout(0, 2, 8, 0, 4),
        1: _layout(1, 2, 8, 4, 8),
    }
    global_array = LoweredArray(
        name="phi",
        storage="global",
        axis_names=("phi",),
        global_shape=(8,),
        local_shape=(8,),
        payload=np.arange(8),
    )

    result = LocalCommunicationAdapter().broadcast(action, global_array, layouts)

    assert result.output_storage == "global"
    assert result.output_shape == (8,)
    assert len(result.output) == 2


def test_local_harness_exchanges_even_phi_halo() -> None:
    arrays = {
        0: _rank_array(0, 2, 8, 0, 4, np.arange(4)),
        1: _rank_array(1, 2, 8, 4, 8, np.arange(4, 8)),
    }

    outputs = dict(exchange_halo_rank_arrays(arrays, width=1, boundary="none"))

    np.testing.assert_array_equal(outputs[0].payload, np.arange(5))
    np.testing.assert_array_equal(outputs[1].payload, np.arange(3, 8))
    assert outputs[0].local_shape == (5,)
    assert outputs[1].local_shape == (5,)


def test_local_harness_exchanges_uneven_phi_halo() -> None:
    arrays = {
        0: _rank_array(0, 2, 11, 0, 6, np.arange(6)),
        1: _rank_array(1, 2, 11, 6, 11, np.arange(6, 11)),
    }

    outputs = dict(exchange_halo_rank_arrays(arrays, width=2, boundary="clamped"))

    np.testing.assert_array_equal(outputs[0].payload, np.arange(8))
    np.testing.assert_array_equal(outputs[1].payload, np.arange(4, 11))


def test_local_harness_halo_width_zero_returns_owned_payload() -> None:
    arrays = {
        0: _rank_array(0, 2, 8, 0, 4, np.arange(4)),
        1: _rank_array(1, 2, 8, 4, 8, np.arange(4, 8)),
    }

    outputs = dict(exchange_halo_rank_arrays(arrays, width=0, boundary="none"))

    np.testing.assert_array_equal(outputs[0].payload, np.arange(4))
    np.testing.assert_array_equal(outputs[1].payload, np.arange(4, 8))


def test_local_adapter_exchanges_halo_from_lowered_action() -> None:
    action = lower_communication_plan(
        CommunicationPlan((requires_halo("phi", 1, boundary="none"),))
    )[0]
    arrays = {
        0: _rank_array(0, 2, 8, 0, 4, np.arange(4)),
        1: _rank_array(1, 2, 8, 4, 8, np.arange(4, 8)),
    }

    result = LocalCommunicationAdapter().exchange_halo(action, arrays)

    assert result.output_storage == "local"
    assert result.metadata == (("operation", "local_halo_exchange"), ("width", 1))
    np.testing.assert_array_equal(dict(result.output)[1].payload, np.arange(3, 8))


def test_local_harness_rejects_periodic_halo_boundary() -> None:
    arrays = {
        0: _rank_array(0, 2, 8, 0, 4, np.arange(4)),
        1: _rank_array(1, 2, 8, 4, 8, np.arange(4, 8)),
    }

    with pytest.raises(LocalCommunicationError, match="clipped"):
        exchange_halo_rank_arrays(arrays, width=1, boundary="periodic")


def test_local_harness_reduces_phi_sum() -> None:
    arrays = {
        0: _rank_array(0, 2, 8, 0, 4, np.arange(4)),
        1: _rank_array(1, 2, 8, 4, 8, np.arange(4, 8)),
    }

    reduced = reduce_rank_arrays(arrays, operation="sum")

    assert reduced.storage == "global"
    assert reduced.axis_names == ()
    assert reduced.global_shape == ()
    assert reduced.payload == np.sum(np.arange(8))


def test_local_harness_reduces_phi_max_and_min_over_remaining_axes() -> None:
    arrays = {
        0: _rank_array_2d(0, 2, 4, 0, 2, [[1, 10], [2, 20]]),
        1: _rank_array_2d(1, 2, 4, 2, 4, [[3, 30], [4, 40]]),
    }

    maximum = reduce_rank_arrays(arrays, operation="max")
    minimum = reduce_rank_arrays(arrays, operation="min")

    assert maximum.axis_names == ("mesh",)
    assert maximum.global_shape == (2,)
    np.testing.assert_array_equal(maximum.payload, np.array([4, 40]))
    np.testing.assert_array_equal(minimum.payload, np.array([1, 10]))


def test_local_adapter_reduces_from_lowered_action() -> None:
    action = lower_communication_plan(
        CommunicationPlan((requires_reduction("phi", operation="sum"),))
    )[0]
    arrays = {
        0: _rank_array(0, 2, 8, 0, 4, np.arange(4)),
        1: _rank_array(1, 2, 8, 4, 8, np.arange(4, 8)),
    }

    result = LocalCommunicationAdapter().reduce(action, arrays)

    assert result.output_storage == "global"
    assert result.output_shape == ()
    assert result.metadata == (("operation", "local_reduction"), ("reduction", "sum"))
    assert result.output.payload == np.sum(np.arange(8))


def test_local_harness_rejects_unknown_reduction_operation() -> None:
    arrays = {
        0: _rank_array(0, 2, 8, 0, 4, np.arange(4)),
        1: _rank_array(1, 2, 8, 4, 8, np.arange(4, 8)),
    }

    with pytest.raises(LocalCommunicationError, match="reduction operation"):
        reduce_rank_arrays(arrays, operation="mean")


def test_local_harness_rejects_missing_rank() -> None:
    with pytest.raises(LocalCommunicationError, match="coverage"):
        gather_rank_arrays({0: _rank_array(0, 2, 8, 0, 4, np.arange(4))})


def test_local_harness_rejects_mismatched_layout_or_axes() -> None:
    with pytest.raises(LocalCommunicationError, match="axis names"):
        gather_rank_arrays(
            {
                0: _rank_array(0, 2, 8, 0, 4, np.arange(4)),
                1: _rank_array(1, 2, 8, 4, 8, np.arange(4, 8), axis_names=("theta",)),
            }
        )

    with pytest.raises(LocalCommunicationError, match="process_count"):
        gather_rank_arrays(
            {
                0: _rank_array(0, 2, 8, 0, 4, np.arange(4)),
                1: _rank_array(1, 3, 8, 4, 8, np.arange(4, 8)),
            }
        )


def _rank_array(
    rank: int,
    process_count: int,
    global_size: int,
    local_start: int,
    local_end: int,
    payload,
    *,
    axis_names: tuple[str, ...] = ("phi",),
) -> LoweredArray:
    payload = np.asarray(payload)
    return LoweredArray(
        name="distribution",
        storage="local",
        axis_names=axis_names,
        global_shape=(global_size,),
        local_shape=tuple(payload.shape),
        payload=payload,
        layout=_layout(rank, process_count, global_size, local_start, local_end),
    )


def _rank_array_2d(
    rank: int,
    process_count: int,
    global_size: int,
    local_start: int,
    local_end: int,
    payload,
) -> LoweredArray:
    payload = np.asarray(payload)
    return LoweredArray(
        name="distribution",
        storage="local",
        axis_names=("phi", "mesh"),
        global_shape=(global_size, payload.shape[1]),
        local_shape=tuple(payload.shape),
        payload=payload,
        layout=_layout(rank, process_count, global_size, local_start, local_end),
    )


def _layout(
    rank: int,
    process_count: int,
    global_size: int,
    local_start: int,
    local_end: int,
) -> ShardingLayout:
    return ShardingLayout(
        axes=(AxisPartition("phi", global_size, local_start, local_end),),
        process_index=rank,
        process_count=process_count,
    )
