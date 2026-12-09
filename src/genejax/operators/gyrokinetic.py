"""Gyrokinetic physics operators and causal RHS decomposition (book §4.2, §4.4).

Represents the three kinetic terms:
- ``StaticVlasovOperator`` (L_sv): parallel streaming + drifts + mirror/flutter,
  parameterized by the mathematical parallel stencil choice (``native`` or ``skew``).
- ``CollisionOperator`` (C): velocity-space collision scattering.
- ``InductionOperator`` (L_ind): inductive parallel electric-field acceleration.

And their causal grouping:
- ``pre_dynamic = L_sv + C`` (feeds generalized Ohm's law for E_parallel)
- ``total = pre_dynamic + L_ind``
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from genejax.kinetic.terms.collision.contract import COLLISION_TERM, CollisionPlan
from genejax.kinetic.terms.induction.contract import INDUCTION_TERM, InductionPlan
from genejax.kinetic.terms.static_vlasov.contract import STATIC_VLASOV_TERM, StaticVlasovPlan
from genejax.kinetic.types import KineticTermInputs, KineticTermResult
from genejax.model.policies import PhysicsPolicy, resolve_execution_policies
from genejax.operators.algebra import _OperatorMixin, sum_operators
from genejax.operators.contracts import OperatorSpec, PhysicsOperator, join_communication
from genejax.sharding.requirements import CommunicationPlan


@dataclass(frozen=True)
class StaticVlasovOperator(_OperatorMixin):
    """Collisionless non-inductive Vlasov operator ``L_sv`` in category Phys."""

    plan: StaticVlasovPlan = field(default_factory=StaticVlasovPlan)
    parallel_stencil: Literal["native", "skew"] = "native"

    def __post_init__(self) -> None:
        PhysicsPolicy(parallel_stencil=self.parallel_stencil)

    @property
    def spec(self) -> OperatorSpec:
        return OperatorSpec(
            name=STATIC_VLASOV_TERM.name,
            inputs=("distribution", *STATIC_VLASOV_TERM.required_fields),
            outputs=("dfdt_static",),
            communication=self.plan.communication,
            math_ops=STATIC_VLASOV_TERM.math_ops,
            metadata=(
                ("parallel_stencil", self.parallel_stencil),
                ("subterms", self.plan.subterms.names),
            ),
        )

    def evaluate(self, inputs: KineticTermInputs) -> KineticTermResult:
        from genejax.kinetic.terms.static_vlasov.builder import build_static_vlasov_rhs

        return build_static_vlasov_rhs(inputs, plan=self.plan)


@dataclass(frozen=True)
class CollisionOperator(_OperatorMixin):
    """Velocity-space collision operator ``C`` in category Phys."""

    plan: CollisionPlan = field(default_factory=CollisionPlan)

    @property
    def spec(self) -> OperatorSpec:
        return OperatorSpec(
            name=COLLISION_TERM.name,
            inputs=("distribution", *COLLISION_TERM.required_fields),
            outputs=("dfdt_collision",),
            communication=self.plan.communication,
            math_ops=COLLISION_TERM.math_ops,
            metadata=(("subterms", self.plan.subterms.names),),
        )

    def evaluate(self, inputs: KineticTermInputs) -> KineticTermResult:
        from genejax.kinetic.terms.collision.builder import build_collision_rhs

        return build_collision_rhs(inputs, plan=self.plan)


@dataclass(frozen=True)
class InductionOperator(_OperatorMixin):
    """Inductive parallel electric-field operator ``L_ind`` in category Phys."""

    plan: InductionPlan = field(default_factory=InductionPlan)

    @property
    def spec(self) -> OperatorSpec:
        return OperatorSpec(
            name=INDUCTION_TERM.name,
            inputs=("distribution", *INDUCTION_TERM.required_fields),
            outputs=("dfdt_induction",),
            communication=CommunicationPlan(),
            math_ops=INDUCTION_TERM.math_ops,
            metadata=(("subterms", self.plan.subterms.names),),
        )

    def evaluate(self, inputs: KineticTermInputs) -> KineticTermResult:
        from genejax.kinetic.terms.induction.builder import build_induction_rhs

        return build_induction_rhs(inputs, plan=self.plan)


@dataclass(frozen=True)
class GyrokineticRhsOperator:
    """Causal decomposition ``L = (L_sv + C) + L_ind`` for gyrokinetic RHS."""

    static_vlasov: StaticVlasovOperator
    collision: CollisionOperator
    induction: InductionOperator

    @property
    def pre_dynamic(self) -> PhysicsOperator:
        """Causal pre-dynamic sum ``L_pre = L_sv + C`` feeding Ohm's law."""

        return sum_operators(self.static_vlasov, self.collision, label="pre_dynamic_rhs")

    @property
    def total(self) -> PhysicsOperator:
        """Full additive kinetic RHS ``L = L_sv + C + L_ind``."""

        return sum_operators(self.static_vlasov, self.collision, self.induction, label="gyrokinetic_rhs")

    @property
    def communication(self) -> CommunicationPlan:
        """Combined communication support ``sigma(L)``."""

        return join_communication(
            self.static_vlasov.communication,
            self.collision.communication,
            self.induction.communication,
        )

    @property
    def spec(self) -> OperatorSpec:
        return self.total.spec


def build_gyrokinetic_rhs_operator(
    static_model: Any | None = None,
    *,
    static_plan: StaticVlasovPlan | None = None,
    collision_plan: CollisionPlan | None = None,
    induction_plan: InductionPlan | None = None,
    parallel_stencil: Literal["native", "skew"] | None = None,
) -> GyrokineticRhsOperator:
    """Construct the backend-neutral gyrokinetic operator tree from a StaticModel."""

    plans = {} if static_model is None else getattr(static_model, "plans", {})
    resolved_static = static_plan or plans.get("static_vlasov") or StaticVlasovPlan()
    resolved_collision = collision_plan or plans.get("collision") or CollisionPlan()
    resolved_induction = induction_plan or plans.get("induction") or InductionPlan()
    resolved_stencil = (
        resolve_execution_policies(model=static_model).physics.parallel_stencil
        if parallel_stencil is None
        else parallel_stencil
    )
    return GyrokineticRhsOperator(
        static_vlasov=StaticVlasovOperator(
            plan=resolved_static,
            parallel_stencil=resolved_stencil,
        ),
        collision=CollisionOperator(plan=resolved_collision),
        induction=InductionOperator(plan=resolved_induction),
    )
