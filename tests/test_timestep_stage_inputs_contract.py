from __future__ import annotations

import numpy as np
import pytest

from genejax.backend.types import LoweredArray
from genejax.kinetic.terms.collision import CollisionPlan, build_collision_rhs
from genejax.kinetic.terms.induction import build_induction_rhs
from genejax.model import StageContext, StaticModel
from genejax.sharding import (
    AppliedCommunicationContext,
    AxisPartition,
    ShardingLayout,
    single_process_layout,
)
from genejax.state import DynamicState, FieldState
from genejax.timestep.stage_inputs import (
    StageInputOverlays,
    build_kinetic_field_stage_inputs,
)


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
