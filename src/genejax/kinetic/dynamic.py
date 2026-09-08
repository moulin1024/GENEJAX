"""Typed dynamic kinetic RHS builder."""

from __future__ import annotations

from genejax.kinetic.rhs import combine_dynamic_terms
from genejax.kinetic.terms.induction import InductionPlan, build_induction_rhs
from genejax.kinetic.types import KineticTermInputs


def build_dynamic_kinetic_rhs(
    induction_inputs: KineticTermInputs,
    *,
    induction_plan: InductionPlan | None = None,
):
    """Build typed dynamic kinetic RHS from induction terms."""

    induction_result = build_induction_rhs(induction_inputs, plan=induction_plan)
    return combine_dynamic_terms(induction_result)
