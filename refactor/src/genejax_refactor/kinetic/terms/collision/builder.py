"""Collision RHS builder."""

from __future__ import annotations

from genejax_refactor.kinetic.terms.collision.contract import (
    CollisionDiagnostics,
    CollisionPlan,
)
from genejax_refactor.kinetic.terms.collision.relaxation import collision_relaxation_rhs
from genejax_refactor.kinetic.types import KineticTermInputs, KineticTermResult


def build_collision_rhs(inputs: KineticTermInputs, *, plan: CollisionPlan | None = None) -> KineticTermResult:
    """Build the currently migrated collision RHS contribution."""

    plan = CollisionPlan.from_inputs(inputs) if plan is None else plan
    rhs = None
    math_ops: list[str] = []

    if plan.include_relaxation:
        target = _required_static_array(inputs, plan.target_name)
        frequency = _required_static_array(inputs, plan.frequency_name)
        rhs = collision_relaxation_rhs(inputs.distribution, target, frequency)

    if rhs is None:
        raise ValueError("collision plan must enable at least one subterm")

    return KineticTermResult(
        rhs=rhs,
        diagnostics=CollisionDiagnostics(
            subterms=plan.subterms,
            math_ops=tuple(math_ops),
            target_name=plan.target_name,
            frequency_name=plan.frequency_name,
        ),
    )


def _required_static_array(inputs: KineticTermInputs, name: str):
    try:
        return inputs.static_arrays[name]
    except KeyError as exc:
        raise ValueError(f"collision term requires static_arrays[{name!r}]") from exc
