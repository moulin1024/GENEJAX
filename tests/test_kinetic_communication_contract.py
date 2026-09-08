from __future__ import annotations


import numpy as np

from genejax.backend import (
    apply_communication_results,
    lower_communication_plan,
)
from genejax.backend.adapter import CommunicationAdapterResult
from genejax.backend.types import LoweredArray
from genejax.kinetic.terms import (
    CollisionPlan,
    StaticVlasovPlan,
    combine_kinetic_term_communication,
)
from genejax.kinetic.terms.collision import build_collision_rhs
from genejax.model import StageContext, StaticModel
from genejax.sharding import (
    AxisPartition,
    ShardingLayout,
)
from genejax.state import DynamicState
from genejax.timestep.stage_inputs import (
    StageInputOverlays,
    build_kinetic_field_stage_inputs,
)


def test_plan_declared_communication_closes_backend_to_physics_loop() -> None:
    static_plan = StaticVlasovPlan(include_phi_advection=True)
    collision_plan = CollisionPlan(target_name="communication:phi:sum")
    communication = combine_kinetic_term_communication(
        static_plan.subterms,
        collision_plan.subterms,
    )
    actions = lower_communication_plan(communication)
    halo, reduction = actions
    layout = _layout()
    halo_distribution = _lowered("distribution", np.arange(5), layout)
    reduced_target = _lowered("distribution", np.ones(4) * 3.0, layout)

    applied = apply_communication_results(
        (
            CommunicationAdapterResult(
                halo,
                output=((0, halo_distribution),),
                output_storage="local",
            ),
            CommunicationAdapterResult(
                reduction,
                output=reduced_target,
                output_storage="global",
            ),
        ),
        required_actions=actions,
    )
    inputs = build_kinetic_field_stage_inputs(
        StageContext(
            StaticModel(kinetic_static_arrays={"collision": {"collision_frequency": 0.5}}),
            DynamicState(0.0, 0, np.arange(4.0), sharding_layout=layout),
            stage_time=0.0,
            stage_index=1,
        ),
        overlays=StageInputOverlays(applied_communication=applied),
    )

    np.testing.assert_array_equal(inputs.static_inputs.distribution, np.arange(5))
    result = build_collision_rhs(inputs.collision_inputs, plan=collision_plan)
    np.testing.assert_allclose(result.rhs, 0.5 * (np.ones(4) * 3.0 - np.arange(4.0)))


def _layout() -> ShardingLayout:
    return ShardingLayout(
        axes=(AxisPartition("phi", 8, 0, 4),),
        process_index=0,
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
