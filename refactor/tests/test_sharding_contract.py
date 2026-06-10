from __future__ import annotations

import json
from dataclasses import replace

import pytest

from genejax_refactor.io import serialize_runtime_report
from genejax_refactor.model import StaticModel
from genejax_refactor.runtime import RuntimePlan, build_runtime_report, run_steps
from genejax_refactor.sharding import (
    AxisPartition,
    ShardingLayout,
    make_sharded_array_spec,
    single_process_layout,
)
from genejax_refactor.state import DynamicState


def test_axis_partition_tracks_owned_range_and_halo_range() -> None:
    axis = AxisPartition(
        name="phi",
        global_size=16,
        local_start=4,
        local_end=8,
        halo_width=2,
    )

    assert axis.local_size == 4
    assert axis.halo_start == 2
    assert axis.halo_end == 10
    assert axis.halo_size == 8


def test_sharding_layout_derives_global_and_local_shapes() -> None:
    layout = single_process_layout(
        {"phi": 8, "mesh": 32, "v_parallel": 16},
        halo_widths={"phi": 1},
    )

    assert layout.global_shape(("phi", "mesh")) == (8, 32)
    assert layout.local_shape(("phi", "mesh")) == (8, 32)
    assert layout.axis("phi").halo_width == 1

    spec = make_sharded_array_spec("distribution", ("phi", "mesh"), layout)

    assert spec.global_shape == (8, 32)
    assert spec.local_shape == (8, 32)
    assert spec.axis_names == ("phi", "mesh")


def test_sharding_layout_rejects_inconsistent_metadata() -> None:
    with pytest.raises(ValueError, match="local range"):
        AxisPartition(name="phi", global_size=8, local_start=6, local_end=4)

    with pytest.raises(ValueError, match="unique"):
        ShardingLayout(
            axes=(
                AxisPartition("phi", 8, 0, 8),
                AxisPartition("phi", 8, 0, 8),
            )
        )

    with pytest.raises(ValueError, match="process_index"):
        ShardingLayout(process_index=1, process_count=1)


def test_runtime_records_preserve_sharding_layout_through_fake_loop() -> None:
    layout = single_process_layout({"phi": 4, "mesh": 8})
    static_model = StaticModel(sharding_layout=layout)
    state = DynamicState(time=0.0, step=0, distribution=0, sharding_layout=layout)
    plan = RuntimePlan(static_model=static_model, dt=0.5, sharding_layout=layout)

    result = run_steps(
        plan,
        state,
        num_steps=2,
        step_function=_preserving_step,
    )

    assert plan.sharding_layout is layout
    assert static_model.sharding_layout is layout
    assert result.state.sharding_layout is layout
    assert result.state.step == 2
    assert result.state.time == 1.0


def test_runtime_report_contains_sharding_metadata_summary() -> None:
    layout = single_process_layout({"phi": 4, "mesh": 8})
    state = DynamicState(time=0.0, step=0, distribution=0, sharding_layout=layout)
    plan = RuntimePlan(static_model=StaticModel(), dt=1.0, sharding_layout=layout)

    result = run_steps(
        plan,
        state,
        num_steps=1,
        step_function=_preserving_step,
    )
    payload = serialize_runtime_report(build_runtime_report(result))

    assert payload["sharding"][0] == ["process_index", 0]
    assert payload["sharding"][1] == ["process_count", 1]
    assert payload["sharding"][2][0] == "axes"
    json.dumps(payload)


def _preserving_step(plan, state):
    return type(
        "StepResult",
        (),
        {
            "state": replace(
                state,
                time=state.time + plan.dt,
                step=state.step + 1,
                distribution=state.distribution + 1,
            ),
            "stage_diagnostics": None,
        },
    )()
