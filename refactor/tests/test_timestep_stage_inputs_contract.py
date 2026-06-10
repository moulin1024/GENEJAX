from __future__ import annotations

import numpy as np
import pytest

from genejax_refactor.backend.types import LoweredArray
from genejax_refactor.field_solver import FieldSolverPlacement
from genejax_refactor.kinetic.terms.collision import CollisionPlan, build_collision_rhs
from genejax_refactor.kinetic.terms.induction import build_induction_rhs
from genejax_refactor.kinetic.terms.static_vlasov import StaticVlasovPlan
from genejax_refactor.model import StageContext, StaticModel
from genejax_refactor.sharding import (
    AppliedCommunicationContext,
    AxisPartition,
    CommunicationPlan,
    RuntimeShardContext,
    ShardingLayout,
    requires_gather,
    requires_halo,
    requires_reduction,
    single_process_layout,
)
from genejax_refactor.state import DynamicState, FieldState
from genejax_refactor.timestep.stage_inputs import (
    StageInputOverlays,
    build_kinetic_field_stage_inputs,
)


def test_build_kinetic_field_stage_inputs_maps_context_records() -> None:
    distribution = object()
    phi = object()
    apar = object()
    bpar = object()
    field_inputs = object()
    field_static = object()
    field_caches = object()
    field_policy = object()
    initial_guess = object()
    placement = FieldSolverPlacement(mode="delegated", device_role="field_solver")
    static_arrays = {
        "static": {"vp": "vp", "vp_advection": "adv"},
        "collision": {"collision_target": "target", "collision_frequency": "nu"},
        "induction": {"epar_coefficient": "coef"},
    }
    context = StageContext(
        static_model=StaticModel(
            kinetic_static_arrays=static_arrays,
            ohm_arrays={"vp": "ohm-vp"},
            field_inputs_static=field_inputs,
            field_static=field_static,
            field_caches=field_caches,
            field_solver_placement=placement,
            policies={
                "field": field_policy,
                "field_initial_guess": initial_guess,
            },
        ),
        state=DynamicState(
            time=1.25,
            step=7,
            distribution=distribution,
            fields=FieldState(phi=phi, apar=apar, bpar=bpar),
        ),
        stage_time=1.5,
        stage_index=2,
    )

    inputs = build_kinetic_field_stage_inputs(context)

    assert inputs.distribution is distribution
    assert inputs.static_inputs.distribution is distribution
    assert inputs.collision_inputs.distribution is distribution
    assert inputs.induction_inputs.distribution is distribution
    assert inputs.static_inputs.static_arrays is static_arrays["static"]
    assert inputs.collision_inputs.static_arrays is static_arrays["collision"]
    assert inputs.induction_inputs.static_arrays is static_arrays["induction"]
    assert inputs.static_inputs.fields == {"phi": phi, "apar": apar, "bpar": bpar}
    assert inputs.collision_inputs.fields == {"phi": phi, "apar": apar, "bpar": bpar}
    assert inputs.induction_inputs.fields == {"phi": phi, "apar": apar, "bpar": bpar}
    assert inputs.ohm_arrays == {"vp": "ohm-vp"}
    assert inputs.field_inputs is field_inputs
    assert inputs.field_static is field_static
    assert inputs.field_caches is field_caches
    assert inputs.field_policy is field_policy
    assert inputs.field_initial_guess is initial_guess
    assert inputs.field_solver_placement is placement
    assert inputs.sharding_layout is None


def test_stage_inputs_apply_halo_distribution_to_static_vlasov_inputs() -> None:
    layout = _layout(rank=1, start=4, end=8)
    local_distribution = np.arange(4, 8)
    halo_distribution = np.arange(3, 8)
    applied = AppliedCommunicationContext(
        halo_distribution_by_rank=((1, _lowered("distribution", halo_distribution, layout)),)
    )
    context = StageContext(
        static_model=StaticModel(),
        state=DynamicState(
            time=0.0,
            step=0,
            distribution=local_distribution,
            sharding_layout=layout,
        ),
        stage_time=0.0,
        stage_index=1,
    )

    inputs = build_kinetic_field_stage_inputs(
        context,
        overlays=StageInputOverlays(applied_communication=applied),
    )

    np.testing.assert_array_equal(inputs.distribution, local_distribution)
    np.testing.assert_array_equal(inputs.static_inputs.distribution, halo_distribution)
    np.testing.assert_array_equal(inputs.collision_inputs.distribution, local_distribution)


def test_collision_inputs_consume_applied_reduction_static_array() -> None:
    layout = _layout(rank=0, start=0, end=4)
    distribution = np.asarray([1.0, 2.0, 3.0, 4.0])
    reduced_target = np.asarray([10.0, 20.0, 30.0, 40.0])
    applied = AppliedCommunicationContext(
        reductions=(("phi:sum", _lowered("distribution", reduced_target, layout)),)
    )
    context = StageContext(
        static_model=StaticModel(kinetic_static_arrays={"collision": {"collision_frequency": 0.5}}),
        state=DynamicState(0.0, 0, distribution, sharding_layout=layout),
        stage_time=0.0,
        stage_index=1,
    )

    inputs = build_kinetic_field_stage_inputs(
        context,
        overlays=StageInputOverlays(applied_communication=applied),
    )
    result = build_collision_rhs(
        inputs.collision_inputs,
        plan=CollisionPlan(target_name="communication:phi:sum"),
    )

    np.testing.assert_allclose(result.rhs, 0.5 * (reduced_target - distribution))


def test_induction_inputs_consume_broadcast_field_payload() -> None:
    layout = _layout(rank=0, start=0, end=2)
    distribution = np.ones((2, 1, 3, 1, 1))
    broadcast_epar = np.asarray([[2.0, 4.0, 8.0], [1.0, 3.0, 9.0]])
    applied = AppliedCommunicationContext(
        broadcast_fields_by_rank=((0, _lowered("epar", broadcast_epar, layout)),)
    )
    context = StageContext(
        static_model=StaticModel(
            kinetic_static_arrays={"induction": {"epar_coefficient": np.ones_like(distribution)}}
        ),
        state=DynamicState(
            0.0,
            0,
            distribution,
            fields=FieldState(epar=np.zeros_like(broadcast_epar)),
            sharding_layout=layout,
        ),
        stage_time=0.0,
        stage_index=1,
    )

    inputs = build_kinetic_field_stage_inputs(
        context,
        overlays=StageInputOverlays(applied_communication=applied),
    )
    result = build_induction_rhs(inputs.induction_inputs)

    np.testing.assert_allclose(result.rhs[:, 0, :, 0, 0], broadcast_epar)


def test_build_kinetic_field_stage_inputs_supports_shared_kinetic_arrays() -> None:
    shared = {"vp": "vp", "collision_frequency": "nu", "epar_coefficient": "coef"}
    distribution = object()
    context = StageContext(
        static_model=StaticModel(kinetic_static_arrays=shared),
        state=DynamicState(time=0.0, step=0, distribution=distribution),
        stage_time=0.0,
        stage_index=1,
    )

    inputs = build_kinetic_field_stage_inputs(context)

    assert inputs.static_inputs.static_arrays is shared
    assert inputs.collision_inputs.static_arrays is shared
    assert inputs.induction_inputs.static_arrays is shared


def test_build_kinetic_field_stage_inputs_carries_state_sharding_layout() -> None:
    layout = single_process_layout({"phi": 4, "mesh": 8})
    context = StageContext(
        static_model=StaticModel(),
        state=DynamicState(
            time=0.0,
            step=0,
            distribution=object(),
            sharding_layout=layout,
        ),
        stage_time=0.0,
        stage_index=1,
    )

    inputs = build_kinetic_field_stage_inputs(context)

    assert context.sharding_layout is layout
    assert inputs.sharding_layout is layout


def test_stage_context_accepts_matching_static_and_state_layouts() -> None:
    layout = single_process_layout({"phi": 4, "mesh": 8})

    context = StageContext(
        static_model=StaticModel(sharding_layout=layout),
        state=DynamicState(
            time=0.0,
            step=0,
            distribution=object(),
            sharding_layout=layout,
        ),
        stage_time=0.0,
        stage_index=1,
    )

    assert context.sharding_layout is layout


def test_stage_context_rejects_conflicting_sharding_layouts() -> None:
    static_layout = single_process_layout({"phi": 4, "mesh": 8})
    state_layout = single_process_layout({"phi": 8, "mesh": 8})

    with pytest.raises(ValueError, match="sharding"):
        StageContext(
            static_model=StaticModel(sharding_layout=static_layout),
            state=DynamicState(
                time=0.0,
                step=0,
                distribution=object(),
                sharding_layout=state_layout,
            ),
            stage_time=0.0,
            stage_index=1,
        )


def test_build_kinetic_field_stage_inputs_applies_overlays() -> None:
    static_arrays = {
        "static": {"vp": "vp"},
        "collision": {"collision_target": "old-target"},
        "induction": {"epar_coefficient": "coef"},
    }
    collision_overlay = {"collision_target": "target", "collision_frequency": "nu"}
    context = StageContext(
        static_model=StaticModel(kinetic_static_arrays=static_arrays),
        state=DynamicState(
            time=0.0,
            step=0,
            distribution=object(),
            fields=FieldState(phi="phi"),
        ),
        stage_time=0.0,
        stage_index=1,
    )

    inputs = build_kinetic_field_stage_inputs(
        context,
        overlays=StageInputOverlays(
            static_arrays={"collision": collision_overlay},
            fields={"epar": "overlay-epar"},
        ),
    )

    assert inputs.static_inputs.static_arrays is static_arrays["static"]
    assert inputs.collision_inputs.static_arrays is collision_overlay
    assert inputs.induction_inputs.static_arrays is static_arrays["induction"]
    assert inputs.static_inputs.fields == {"phi": "phi", "epar": "overlay-epar"}
    assert inputs.collision_inputs.fields == {"phi": "phi", "epar": "overlay-epar"}
    assert inputs.induction_inputs.fields == {"phi": "phi", "epar": "overlay-epar"}


def test_build_kinetic_field_stage_inputs_carries_communication_overlay() -> None:
    plan = CommunicationPlan((requires_halo("phi", 2),))
    context = StageContext(
        static_model=StaticModel(),
        state=DynamicState(time=0.0, step=0, distribution=object()),
        stage_time=0.0,
        stage_index=1,
    )

    inputs = build_kinetic_field_stage_inputs(
        context,
        overlays=StageInputOverlays(communication_plan=plan),
    )

    assert inputs.communication_plan == plan


def test_build_kinetic_field_stage_inputs_merges_shard_context_communication() -> None:
    layout = single_process_layout({"phi": 4, "mesh": 8})
    context = StageContext(
        static_model=StaticModel(sharding_layout=layout),
        state=DynamicState(time=0.0, step=0, distribution=object()),
        stage_time=0.0,
        stage_index=1,
        shard_context=RuntimeShardContext(
            layout=layout,
            communication_plan=CommunicationPlan((requires_halo("phi", 1),)),
        ),
    )

    inputs = build_kinetic_field_stage_inputs(
        context,
        overlays=StageInputOverlays(
            communication_plan=CommunicationPlan((requires_reduction("phi"),))
        ),
    )

    assert inputs.shard_context is context.shard_context
    assert inputs.communication_plan.requirements == (
        requires_halo("phi", 1),
        requires_reduction("phi"),
    )


def test_build_kinetic_field_stage_inputs_auto_aggregates_stage_communication() -> None:
    layout = _phi_mesh_layout(rank=0, start=0, end=4)
    context = StageContext(
        static_model=StaticModel(
            sharding_layout=layout,
            field_solver_placement=FieldSolverPlacement(mode="delegated", device_role="field_solver"),
            plans={
                "static_vlasov": StaticVlasovPlan(include_phi_advection=True),
                "collision": CollisionPlan(target_name="communication:phi:sum"),
            },
        ),
        state=DynamicState(0.0, 0, object(), sharding_layout=layout),
        stage_time=0.0,
        stage_index=1,
        shard_context=RuntimeShardContext(
            layout=layout,
            communication_plan=CommunicationPlan((requires_halo("phi", 1, boundary="none"),)),
        ),
    )

    inputs = build_kinetic_field_stage_inputs(
        context,
        overlays=StageInputOverlays(
            communication_plan=CommunicationPlan((requires_reduction("phi", operation="sum"),))
        ),
    )

    assert inputs.communication_plan.requirements == (
        requires_halo("phi", 1, boundary="none"),
        requires_halo("phi", 2, boundary="none"),
        requires_reduction("phi", operation="sum"),
        requires_gather("phi", target="process"),
        requires_gather("phi", target="all"),
    )


def test_build_kinetic_field_stage_inputs_rejects_non_mapping_group() -> None:
    context = StageContext(
        static_model=StaticModel(kinetic_static_arrays={"static": object()}),
        state=DynamicState(time=0.0, step=0, distribution=object()),
        stage_time=0.0,
        stage_index=1,
    )

    with pytest.raises(TypeError, match="static"):
        build_kinetic_field_stage_inputs(context)


def test_build_kinetic_field_stage_inputs_rejects_non_mapping_overlay() -> None:
    context = StageContext(
        static_model=StaticModel(),
        state=DynamicState(time=0.0, step=0, distribution=object()),
        stage_time=0.0,
        stage_index=1,
    )

    with pytest.raises(TypeError, match="collision"):
        build_kinetic_field_stage_inputs(
            context,
            overlays=StageInputOverlays(static_arrays={"collision": object()}),
        )


def _layout(*, rank: int, start: int, end: int) -> ShardingLayout:
    return ShardingLayout(
        axes=(AxisPartition("phi", 8, start, end),),
        process_index=rank,
        process_count=2,
    )


def _phi_mesh_layout(*, rank: int, start: int, end: int) -> ShardingLayout:
    return ShardingLayout(
        axes=(
            AxisPartition("phi", 8, start, end),
            AxisPartition("mesh", 4, 0, 4),
        ),
        process_index=rank,
        process_count=2,
    )


def _lowered(name: str, payload, layout: ShardingLayout) -> LoweredArray:
    payload = np.asarray(payload)
    return LoweredArray(
        name=name,
        storage="local",
        axis_names=("phi",),
        global_shape=(8,),
        local_shape=tuple(payload.shape),
        payload=payload,
        layout=layout,
    )
