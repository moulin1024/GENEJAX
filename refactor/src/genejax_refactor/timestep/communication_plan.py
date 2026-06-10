"""Build stage communication plans from context and overlays."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from genejax_refactor.model import StageContext
from genejax_refactor.sharding import CommunicationPlan
from genejax_refactor.timestep.stage import kinetic_field_stage_communication_plan


def communication_plan_from_context(
    context: StageContext,
    *,
    overlay_plan: CommunicationPlan,
    static_vlasov_plan: Any | None = None,
    collision_plan: Any | None = None,
    induction_plan: Any | None = None,
) -> CommunicationPlan:
    """Build one stage communication plan from model plans and overlays."""

    plans: Mapping[str, Any] = context.static_model.plans
    return kinetic_field_stage_communication_plan(
        static_plan=_plan_override(static_vlasov_plan, plans, "static_vlasov"),
        collision_plan=_plan_override(collision_plan, plans, "collision"),
        induction_plan=_plan_override(induction_plan, plans, "induction"),
        field_solver_placement=context.static_model.field_solver_placement,
        layout=context.sharding_layout,
        shard_context=context.shard_context,
        overlay_plan=overlay_plan,
    )


def _plan_override(overlay, plans: Mapping[str, Any], key: str):
    if overlay is not None:
        return overlay
    return plans.get(key)
