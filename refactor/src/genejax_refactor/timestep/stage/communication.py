"""Stage-level communication requirement aggregation."""

from __future__ import annotations

from genejax_refactor.field_solver import field_solver_communication_plan
from genejax_refactor.kinetic.terms import (
    CollisionPlan,
    InductionPlan,
    StaticVlasovPlan,
    combine_kinetic_term_communication,
)
from genejax_refactor.sharding import RuntimeShardContext, ShardingLayout
from genejax_refactor.sharding.requirements import CommunicationPlan, combine_requirements
from genejax_refactor.timestep.stage.types import KineticFieldStageInputs


def kinetic_field_stage_communication_plan(
    *,
    static_plan: StaticVlasovPlan | None = None,
    collision_plan: CollisionPlan | None = None,
    induction_plan: InductionPlan | None = None,
    field_solver_placement=None,
    layout: ShardingLayout | None = None,
    shard_context: RuntimeShardContext | None = None,
    overlay_plan: CommunicationPlan | None = None,
) -> CommunicationPlan:
    """Build communication requirements for one kinetic-field stage."""

    static_plan = StaticVlasovPlan() if static_plan is None else static_plan
    collision_plan = CollisionPlan() if collision_plan is None else collision_plan
    induction_plan = InductionPlan() if induction_plan is None else induction_plan
    overlay_plan = CommunicationPlan() if overlay_plan is None else overlay_plan
    runtime_plan = CommunicationPlan() if shard_context is None else shard_context.communication_plan
    solver_plan = (
        CommunicationPlan()
        if field_solver_placement is None
        else field_solver_communication_plan(field_solver_placement, layout)
    )
    kinetic_plan = combine_kinetic_term_communication(
        static_plan.subterms,
        collision_plan.subterms,
        induction_plan.subterms,
    )
    return combine_requirements(runtime_plan, kinetic_plan, solver_plan, overlay_plan)


def stage_communication_plan(
    inputs: KineticFieldStageInputs,
) -> CommunicationPlan:
    """Return communication requirements declared for one stage."""

    return inputs.communication_plan
