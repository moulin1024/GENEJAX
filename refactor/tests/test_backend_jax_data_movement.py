from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from genejax_refactor.backend import (  # noqa: E402
    JaxCommunicationAdapter,
    LocalCommunicationError,
    broadcast_global_array,
    exchange_halo_rank_arrays,
    gather_rank_arrays,
    lower_communication_plan,
    reduce_rank_arrays,
)
from genejax_refactor.backend.types import LoweredArray  # noqa: E402
from genejax_refactor.sharding import (  # noqa: E402
    AxisPartition,
    CommunicationPlan,
    ShardingLayout,
    requires_gather,
    requires_halo,
    requires_reduction,
)


def test_jax_adapter_matches_local_gather_reduction_and_halo() -> None:
    arrays = _arrays_by_rank()
    adapter = JaxCommunicationAdapter()
    gather, reduction, halo = lower_communication_plan(
        CommunicationPlan(
            (
                requires_gather("phi"),
                requires_reduction("phi", operation="sum"),
                requires_halo("phi", 1, boundary="none"),
            )
        )
    )

    local_gather = gather_rank_arrays(_local_arrays_by_rank())
    jax_gather = adapter.gather(gather, arrays).output
    assert jax_gather.storage == "backend"
    np.testing.assert_array_equal(np.asarray(jax_gather.payload), local_gather.payload)

    local_reduction = reduce_rank_arrays(_local_arrays_by_rank(), operation="sum")
    jax_reduction = adapter.reduce(reduction, arrays).output
    assert jax_reduction.storage == "backend"
    np.testing.assert_array_equal(np.asarray(jax_reduction.payload), local_reduction.payload)

    local_halo = dict(exchange_halo_rank_arrays(_local_arrays_by_rank(), width=1, boundary="none"))
    jax_halo = dict(adapter.exchange_halo(halo, arrays).output)
    assert jax_halo[1].storage == "backend"
    np.testing.assert_array_equal(np.asarray(jax_halo[1].payload), local_halo[1].payload)


def test_jax_adapter_matches_local_uneven_gather() -> None:
    adapter = JaxCommunicationAdapter()
    action = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))[0]

    local = gather_rank_arrays(_local_uneven_arrays_by_rank())
    output = adapter.gather(action, _jax_arrays_by_rank(_local_uneven_arrays_by_rank())).output

    assert output.global_shape == (11,)
    np.testing.assert_array_equal(np.asarray(output.payload), local.payload)


def test_jax_adapter_matches_local_2d_reduction_ops() -> None:
    adapter = JaxCommunicationAdapter()
    local_arrays = _local_2d_arrays_by_rank()
    jax_arrays = _jax_arrays_by_rank(local_arrays)

    for operation in ("sum", "max", "min"):
        action = lower_communication_plan(
            CommunicationPlan((requires_reduction("phi", operation=operation),))
        )[0]
        local = reduce_rank_arrays(local_arrays, operation=operation)
        output = adapter.reduce(action, jax_arrays).output

        assert output.axis_names == ("mesh",)
        assert output.global_shape == (2,)
        np.testing.assert_array_equal(np.asarray(output.payload), local.payload)


def test_jax_adapter_matches_local_broadcast() -> None:
    adapter = JaxCommunicationAdapter()
    action = lower_communication_plan(CommunicationPlan((requires_gather("phi"),)))[0]
    global_array = LoweredArray(
        name="field",
        storage="backend",
        axis_names=("phi",),
        global_shape=(8,),
        local_shape=(8,),
        payload=jax.numpy.asarray(np.arange(8)),
    )
    layouts = {0: _layout(0, 2, 8, 0, 4), 1: _layout(1, 2, 8, 4, 8)}

    local = dict(broadcast_global_array(_local_global_array(), layouts))
    output = dict(adapter.broadcast(action, global_array, layouts).output)

    assert output[0].storage == "backend"
    assert output[1].storage == "backend"
    np.testing.assert_array_equal(np.asarray(output[0].payload), local[0].payload)
    np.testing.assert_array_equal(np.asarray(output[1].payload), local[1].payload)


def test_jax_adapter_rejects_periodic_halo() -> None:
    adapter = JaxCommunicationAdapter()
    action = lower_communication_plan(
        CommunicationPlan((requires_halo("phi", 1, boundary="periodic"),))
    )[0]

    with pytest.raises(LocalCommunicationError, match="clipped"):
        adapter.exchange_halo(action, _arrays_by_rank())


def _arrays_by_rank():
    return _jax_arrays_by_rank(_local_arrays_by_rank())


def _jax_arrays_by_rank(local_arrays):
    return {
        rank: LoweredArray(
            name=array.name,
            storage="backend",
            axis_names=array.axis_names,
            global_shape=array.global_shape,
            local_shape=array.local_shape,
            payload=jax.numpy.asarray(array.payload),
            layout=array.layout,
        )
        for rank, array in local_arrays.items()
    }


def _local_arrays_by_rank():
    return {
        0: LoweredArray(
            "distribution",
            "local",
            ("phi",),
            (8,),
            (4,),
            np.arange(4),
            _layout(0, 2, 8, 0, 4),
        ),
        1: LoweredArray(
            "distribution",
            "local",
            ("phi",),
            (8,),
            (4,),
            np.arange(4, 8),
            _layout(1, 2, 8, 4, 8),
        ),
    }


def _local_uneven_arrays_by_rank():
    return {
        0: LoweredArray(
            "distribution",
            "local",
            ("phi",),
            (11,),
            (6,),
            np.arange(6),
            _layout(0, 2, 11, 0, 6),
        ),
        1: LoweredArray(
            "distribution",
            "local",
            ("phi",),
            (11,),
            (5,),
            np.arange(6, 11),
            _layout(1, 2, 11, 6, 11),
        ),
    }


def _local_2d_arrays_by_rank():
    return {
        0: LoweredArray(
            "distribution",
            "local",
            ("phi", "mesh"),
            (4, 2),
            (2, 2),
            np.array([[1, 10], [2, 20]]),
            _layout(0, 2, 4, 0, 2),
        ),
        1: LoweredArray(
            "distribution",
            "local",
            ("phi", "mesh"),
            (4, 2),
            (2, 2),
            np.array([[3, 30], [4, 40]]),
            _layout(1, 2, 4, 2, 4),
        ),
    }


def _local_global_array():
    return LoweredArray("field", "global", ("phi",), (8,), (8,), np.arange(8))


def _layout(rank: int, process_count: int, global_size: int, start: int, end: int):
    return ShardingLayout(
        axes=(AxisPartition("phi", global_size, start, end),),
        process_index=rank,
        process_count=process_count,
    )
