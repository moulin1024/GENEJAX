from __future__ import annotations

import pytest

from genejax_refactor.model import StaticModel
from genejax_refactor.runtime import RuntimePlan, prepare_runtime_plan
from genejax_refactor.sharding import AxisShardingSpec, ProcessInfo, ShardingSpec
from genejax_refactor.state import StateAllocationSpec, StateAxes, allocate_dynamic_state


def test_allocate_dynamic_state_uses_rank_local_distribution_shape() -> None:
    spec = ShardingSpec((AxisShardingSpec("phi", parts=2, halo_width=1),))
    axis_sizes = {
        "phi": 11,
        "species": 2,
        "mesh": 4,
        "v_parallel": 3,
        "mu": 5,
    }
    rank0 = prepare_runtime_plan(
        RuntimePlan(static_model=StaticModel(), dt=0.25, sharding_spec=spec),
        axis_sizes,
        process_info=ProcessInfo(0, 2),
    )
    rank1 = prepare_runtime_plan(
        RuntimePlan(static_model=StaticModel(), dt=0.25, sharding_spec=spec),
        axis_sizes,
        process_info=ProcessInfo(1, 2),
    )

    state0 = allocate_dynamic_state(rank0.sharding_layout)
    state1 = allocate_dynamic_state(rank1.sharding_layout)

    assert state0.distribution.array.shape == (6, 2, 4, 3, 5)
    assert state1.distribution.array.shape == (5, 2, 4, 3, 5)
    assert state0.distribution.storage == "local"
    assert state0.fields.phi.array.shape == (11, 4)
    assert state0.fields.phi.storage == "global"
    assert state0.sharding_layout is rank0.sharding_layout


def test_allocate_dynamic_state_can_allocate_local_field_views() -> None:
    axis_sizes = {
        "phi": 8,
        "species": 1,
        "mesh": 4,
        "v_parallel": 2,
        "mu": 1,
    }
    plan = prepare_runtime_plan(
        RuntimePlan(
            static_model=StaticModel(),
            dt=0.25,
            sharding_spec=ShardingSpec((AxisShardingSpec("phi", parts=2),)),
        ),
        axis_sizes,
        process_info=ProcessInfo(1, 2),
    )

    state = allocate_dynamic_state(
        plan.sharding_layout,
        spec=StateAllocationSpec(field_storage="local", field_names=("phi",)),
    )

    assert state.fields.phi.array.shape == (4, 4)
    assert state.fields.phi.storage == "local"


def test_state_axes_rejects_invalid_storage_mode() -> None:
    with pytest.raises(ValueError, match="storage"):
        StateAxes(storage="remote")
