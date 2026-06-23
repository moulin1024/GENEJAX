"""Typed pre-dynamic kinetic RHS builder."""

from __future__ import annotations

from genejax_refactor.kinetic.rhs import combine_pre_dynamic_terms
from genejax_refactor.kinetic.terms.collision import CollisionPlan, build_collision_rhs
from genejax_refactor.kinetic.terms.static_vlasov import StaticVlasovPlan, build_static_vlasov_rhs
from genejax_refactor.kinetic.types import KineticTermInputs


def build_pre_dynamic_kinetic_rhs(
    static_inputs: KineticTermInputs,
    collision_inputs: KineticTermInputs,
    *,
    static_plan: StaticVlasovPlan | None = None,
    collision_plan: CollisionPlan | None = None,
    dfdvp=None,
    hyp_vp=None,
    vp_halo=None,
    dfdphi=None,
):
    """Build typed pre-dynamic kinetic RHS from static Vlasov and collision terms."""

    static_result = build_static_vlasov_rhs(
        static_inputs,
        plan=static_plan,
        dfdvp=dfdvp,
        hyp_vp=hyp_vp,
        vp_halo=vp_halo,
        dfdphi=dfdphi,
    )
    collision_result = build_collision_rhs(collision_inputs, plan=collision_plan)
    return combine_pre_dynamic_terms(static_result, collision_result)
