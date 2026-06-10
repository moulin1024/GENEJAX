from __future__ import annotations

from dataclasses import asdict

import numpy as np

from genejax_refactor.backend import (
    apply_communication_results,
    lower_communication_plan,
)
from genejax_refactor.backend.adapter import CommunicationAdapterResult
from genejax_refactor.backend.types import LoweredArray
from genejax_refactor.kinetic.terms import (
    CollisionPlan,
    CollisionSubterms,
    InductionSubterms,
    StaticVlasovPlan,
    StaticVlasovSubterms,
    TermCommunication,
    combine_kinetic_term_communication,
)
from genejax_refactor.kinetic.terms.collision import build_collision_rhs
from genejax_refactor.model import StageContext, StaticModel
from genejax_refactor.sharding import (
    AxisPartition,
    ShardingLayout,
    requires_halo,
    requires_reduction,
)
from genejax_refactor.sharding.requirements import CommunicationPlan
from genejax_refactor.state import DynamicState
from genejax_refactor.timestep.stage_inputs import (
    StageInputOverlays,
    build_kinetic_field_stage_inputs,
)


def test_kinetic_subterms_default_to_empty_communication_plans() -> None:
    assert StaticVlasovSubterms().communication == CommunicationPlan()
    assert CollisionSubterms().communication == CommunicationPlan()
    assert InductionSubterms().communication == CommunicationPlan()


def test_kinetic_term_communication_combines_manual_requirements() -> None:
    static = StaticVlasovSubterms(
        communication=CommunicationPlan((requires_halo("phi", 2),))
    )
    collision = CollisionSubterms(
        communication=CommunicationPlan((requires_reduction("species"),))
    )
    induction = InductionSubterms(
        communication=CommunicationPlan((requires_halo("phi", 2),))
    )

    plan = combine_kinetic_term_communication(static, collision, induction)

    assert plan.requirements == (
        requires_halo("phi", 2),
        requires_reduction("species"),
    )


def test_term_communication_groups_plans_by_kinetic_phase() -> None:
    grouped = TermCommunication(
        static_vlasov=CommunicationPlan((requires_halo("phi", 1),)),
        collision=CommunicationPlan((requires_reduction("species"),)),
    )

    assert combine_kinetic_term_communication(grouped) == grouped.combined
    assert asdict(grouped.combined) == {
        "requirements": (
            {"axis": "phi", "width": 1, "boundary": "periodic"},
            {"axis": "species", "operation": "sum"},
        )
    }


def test_static_vlasov_plan_declares_phi_halo_when_phi_advection_is_enabled() -> None:
    plan = StaticVlasovPlan(include_phi_advection=True)

    assert plan.subterms.communication.requirements == (
        requires_halo("phi", 2, boundary="none"),
    )


def test_collision_plan_declares_reduction_for_communication_target() -> None:
    plan = CollisionPlan(target_name="communication:phi:sum")

    assert plan.subterms.communication.requirements == (
        requires_reduction("phi", operation="sum"),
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
