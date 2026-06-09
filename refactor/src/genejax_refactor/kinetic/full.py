"""Typed full kinetic RHS builder."""

from __future__ import annotations

from genejax_refactor.kinetic.dynamic import build_dynamic_kinetic_rhs
from genejax_refactor.kinetic.pre_dynamic import build_pre_dynamic_kinetic_rhs
from genejax_refactor.kinetic.rhs import combine_full_kinetic_terms
from genejax_refactor.kinetic.terms.collision import CollisionPlan
from genejax_refactor.kinetic.terms.induction import InductionPlan
from genejax_refactor.kinetic.terms.static_vlasov import StaticVlasovPlan
from genejax_refactor.kinetic.types import KineticTermInputs


def build_full_kinetic_rhs(
    static_inputs: KineticTermInputs,
    collision_inputs: KineticTermInputs,
    induction_inputs: KineticTermInputs,
    *,
    static_plan: StaticVlasovPlan | None = None,
    collision_plan: CollisionPlan | None = None,
    induction_plan: InductionPlan | None = None,
    dfdvp=None,
    dfdphi=None,
):
    """Build typed full kinetic RHS from static, collision, and induction terms."""

    pre_dynamic = build_pre_dynamic_kinetic_rhs(
        static_inputs,
        collision_inputs,
        static_plan=static_plan,
        collision_plan=collision_plan,
        dfdvp=dfdvp,
        dfdphi=dfdphi,
    )
    dynamic = build_dynamic_kinetic_rhs(induction_inputs, induction_plan=induction_plan)
    return combine_full_kinetic_terms(pre_dynamic, dynamic)
