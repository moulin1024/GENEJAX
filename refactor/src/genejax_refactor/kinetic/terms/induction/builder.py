"""Dynamic induction RHS builder."""

from __future__ import annotations

from genejax_refactor.kinetic.terms.induction.contract import (
    InductionDiagnostics,
    InductionPlan,
)
from genejax_refactor.kinetic.terms.induction.epar import (
    dynamic_induction_rhs_from_distribution,
    expand_epar_for_distribution,
    induction_epar_rhs,
)
from genejax_refactor.kinetic.types import KineticTermInputs, KineticTermResult


def build_induction_rhs(
    inputs: KineticTermInputs,
    *,
    plan: InductionPlan | None = None,
) -> KineticTermResult:
    """Build the currently migrated dynamic induction RHS contribution."""

    plan = InductionPlan() if plan is None else plan
    rhs = None
    math_ops: list[str] = []

    if plan.include_epar:
        epar_field = _required_field(inputs, plan.field_name)
        if inputs.static_arrays.get("production_dynamic_rhs"):
            rhs = dynamic_induction_rhs_from_distribution(
                inputs.distribution,
                epar_field,
                inputs.static_arrays["dynamic_arrays"],
            )
            math_ops.append("production_dynamic_induction_kernel")
        else:
            epar = expand_epar_for_distribution(epar_field, inputs.distribution)
            coefficient = _required_static_array(inputs, plan.coefficient_name)
            rhs = induction_epar_rhs(epar, coefficient)
            math_ops.append("induction_epar_rhs")

    if rhs is None:
        raise ValueError("induction plan must enable at least one subterm")

    return KineticTermResult(
        rhs=rhs,
        diagnostics=InductionDiagnostics(
            subterms=plan.subterms,
            math_ops=tuple(math_ops),
            field_name=plan.field_name,
            coefficient_name=plan.coefficient_name,
        ),
    )


def _required_field(inputs: KineticTermInputs, name: str):
    try:
        return inputs.fields[name]
    except KeyError as exc:
        raise ValueError(f"induction term requires fields[{name!r}]") from exc


def _required_static_array(inputs: KineticTermInputs, name: str):
    try:
        return inputs.static_arrays[name]
    except KeyError as exc:
        raise ValueError(f"induction term requires static_arrays[{name!r}]") from exc
