from __future__ import annotations

from dataclasses import replace

import pytest

from genejax_refactor.model import StageContext, StaticModel
from genejax_refactor.runtime import RuntimePlan, prepare_runtime_plan, run_one_step
from genejax_refactor.sharding import (
    AxisShardingSpec,
    CommunicationPlan,
    ProcessInfo,
    ShardingSpec,
    requires_halo,
    single_process_layout,
)
from genejax_refactor.state import DynamicState
from genejax_refactor.timestep.stage_inputs import build_kinetic_field_stage_inputs


def test_prepare_runtime_plan_resolves_single_process_default_layout() -> None:
    plan = prepare_runtime_plan(
        RuntimePlan(static_model=StaticModel(), dt=0.25),
        {"phi": 4, "mesh": 8},
    )

    assert plan.sharding_layout is not None
    assert plan.static_model.sharding_layout is plan.sharding_layout
    assert plan.shard_context is not None
    assert plan.shard_context.layout is plan.sharding_layout
    assert plan.sharding_layout.local_shape(("phi", "mesh")) == (4, 8)


def test_prepare_runtime_plan_resolves_rank_local_layout_from_spec() -> None:
    spec = ShardingSpec((AxisShardingSpec("phi", parts=2, halo_width=1),))

    rank0 = prepare_runtime_plan(
        RuntimePlan(static_model=StaticModel(), dt=0.25, sharding_spec=spec),
        {"phi": 11, "mesh": 8},
        process_info=ProcessInfo(0, 2),
    )
    rank1 = prepare_runtime_plan(
        RuntimePlan(static_model=StaticModel(), dt=0.25, sharding_spec=spec),
        {"phi": 11, "mesh": 8},
        process_info=ProcessInfo(1, 2),
    )

    assert rank0.sharding_layout.axis("phi").local_start == 0
    assert rank0.sharding_layout.axis("phi").local_end == 6
    assert rank0.sharding_layout.axis("phi").halo_width == 1
    assert rank1.sharding_layout.axis("phi").local_start == 6
    assert rank1.sharding_layout.axis("phi").local_end == 11
    assert rank1.static_model.sharding_spec is spec


def test_prepare_runtime_plan_rejects_conflicting_specs_and_layouts() -> None:
    spec_a = ShardingSpec((AxisShardingSpec("phi", parts=2),))
    spec_b = ShardingSpec((AxisShardingSpec("mesh", parts=2),))
    layout_a = single_process_layout({"phi": 4})
    layout_b = single_process_layout({"phi": 8})

    with pytest.raises(ValueError, match="spec"):
        prepare_runtime_plan(
            RuntimePlan(
                static_model=StaticModel(sharding_spec=spec_b),
                dt=0.25,
                sharding_spec=spec_a,
            ),
            {"phi": 4, "mesh": 8},
            process_info=ProcessInfo(0, 2),
        )

    with pytest.raises(ValueError, match="layout"):
        prepare_runtime_plan(
            RuntimePlan(
                static_model=StaticModel(sharding_layout=layout_b),
                dt=0.25,
                sharding_layout=layout_a,
            ),
            {"phi": 4},
        )


def test_prepared_plan_layout_reaches_stage_inputs_through_fake_runner() -> None:
    spec = ShardingSpec((AxisShardingSpec("phi", parts=2),))
    plan = prepare_runtime_plan(
        RuntimePlan(
            static_model=StaticModel(
                kinetic_static_arrays={"vp": "vp"},
            ),
            dt=0.5,
            sharding_spec=spec,
        ),
        {"phi": 8, "mesh": 4},
        process_info=ProcessInfo(1, 2),
    )
    state = DynamicState(time=0.0, step=0, distribution="f")
    seen = {}

    def fake_step(plan_arg, state_arg):
        context = StageContext(
            static_model=plan_arg.static_model,
            state=replace(state_arg, sharding_layout=plan_arg.sharding_layout),
            stage_time=state_arg.time,
            stage_index=1,
            shard_context=plan_arg.shard_context,
        )
        inputs = build_kinetic_field_stage_inputs(context)
        seen["layout"] = inputs.sharding_layout
        seen["shard_context"] = inputs.shard_context
        return type(
            "StepResult",
            (),
            {
                "state": replace(
                    state_arg,
                    time=state_arg.time + plan_arg.dt,
                    step=state_arg.step + 1,
                    sharding_layout=plan_arg.sharding_layout,
                ),
                "stage_diagnostics": None,
            },
        )()

    result = run_one_step(plan, state, step_function=fake_step)

    assert seen["layout"] is plan.sharding_layout
    assert seen["shard_context"] is plan.shard_context
    assert result.state.sharding_layout is plan.sharding_layout


def test_prepare_runtime_plan_binds_runtime_communication_plan() -> None:
    plan = prepare_runtime_plan(
        RuntimePlan(static_model=StaticModel(), dt=0.25),
        {"phi": 4},
        communication_plan=CommunicationPlan((requires_halo("phi", 2),)),
    )

    assert plan.shard_context.communication_plan.requirements == (requires_halo("phi", 2),)
