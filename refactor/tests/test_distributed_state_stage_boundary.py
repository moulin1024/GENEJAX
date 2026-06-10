from __future__ import annotations

import pytest

from genejax_refactor.field_solver import FieldSolverPlacement, field_solver_communication_plan
from genejax_refactor.kinetic import KineticTermInputs
from genejax_refactor.model import StageContext, StaticModel
from genejax_refactor.runtime import RuntimePlan, prepare_runtime_plan
from genejax_refactor.sharding import (
    AxisShardingSpec,
    ProcessInfo,
    ShardingSpec,
    make_local_array_view,
)
from genejax_refactor.state import StateAllocationSpec, allocate_dynamic_state
from genejax_refactor.timestep.stage import (
    KineticFieldStageInputs,
    validate_kinetic_field_stage_inputs,
)
from genejax_refactor.timestep.stage_inputs import (
    StageInputOverlays,
    build_kinetic_field_stage_inputs,
)

AXIS_SIZES = {
    "phi": 8,
    "species": 1,
    "mesh": 4,
    "v_parallel": 2,
    "mu": 1,
}


def test_fake_distributed_state_reaches_stage_boundary_with_gather_plan() -> None:
    placement = FieldSolverPlacement(mode="delegated", device_role="field_solver")
    plan = _prepared_rank_plan(placement)
    state = allocate_dynamic_state(plan.sharding_layout)
    gather_plan = field_solver_communication_plan(placement, plan.sharding_layout)
    context = StageContext(
        static_model=plan.static_model,
        state=state,
        stage_time=0.0,
        stage_index=1,
        shard_context=plan.shard_context,
    )

    inputs = build_kinetic_field_stage_inputs(
        context,
        overlays=StageInputOverlays(communication_plan=gather_plan),
    )
    validate_kinetic_field_stage_inputs(inputs)

    assert inputs.distribution.array.shape == (4, 1, 4, 2, 1)
    assert inputs.sharding_layout is plan.sharding_layout
    assert inputs.shard_context is plan.shard_context
    assert inputs.communication_plan.requirements == gather_plan.requirements


def test_stage_boundary_auto_declares_gather_for_delegated_single_gpu_field_solver() -> None:
    placement = FieldSolverPlacement(mode="delegated", device_role="field_solver")
    plan = _prepared_rank_plan(placement)
    state = allocate_dynamic_state(
        plan.sharding_layout,
        spec=StateAllocationSpec(field_storage="local"),
    )
    context = StageContext(
        static_model=plan.static_model,
        state=state,
        stage_time=0.0,
        stage_index=1,
        shard_context=plan.shard_context,
    )
    inputs = build_kinetic_field_stage_inputs(context)

    validate_kinetic_field_stage_inputs(inputs)

    assert inputs.communication_plan.requirements == field_solver_communication_plan(
        placement,
        plan.sharding_layout,
    ).requirements


def test_stage_boundary_rejects_distribution_axis_mismatch() -> None:
    plan = _prepared_rank_plan(FieldSolverPlacement())
    bad_distribution = make_local_array_view(
        "distribution",
        type("Array", (), {"shape": (4, 4)})(),
        ("phi", "mesh"),
        plan.sharding_layout,
    )
    inputs = KineticFieldStageInputs(
        distribution=bad_distribution,
        static_inputs=KineticTermInputs(distribution=bad_distribution),
        collision_inputs=KineticTermInputs(distribution=bad_distribution),
        induction_inputs=KineticTermInputs(distribution=bad_distribution),
        field_inputs=None,
        field_static=None,
        field_caches=None,
        sharding_layout=plan.sharding_layout,
    )

    with pytest.raises(ValueError, match="axes"):
        validate_kinetic_field_stage_inputs(inputs)


def _prepared_rank_plan(placement: FieldSolverPlacement):
    spec = ShardingSpec((AxisShardingSpec("phi", parts=2),))
    return prepare_runtime_plan(
        RuntimePlan(
            static_model=StaticModel(field_solver_placement=placement),
            dt=0.25,
            sharding_spec=spec,
        ),
        AXIS_SIZES,
        process_info=ProcessInfo(0, 2),
    )
