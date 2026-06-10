"""Collision term contracts."""

from __future__ import annotations

from dataclasses import dataclass

from genejax_refactor.kinetic.types import KineticTermInputs, KineticTermRequest
from genejax_refactor.sharding.requirements import (
    CommunicationPlan,
    ReductionOp,
    requires_reduction,
)

COLLISION_TERM = KineticTermRequest(
    name="collision",
    required_fields=(),
    math_ops=("quadrature", "reductions"),
)


@dataclass(frozen=True)
class CollisionSubterms:
    """Collision subterms included in one RHS contribution."""

    relaxation: bool = True
    communication: CommunicationPlan = CommunicationPlan()

    @property
    def names(self) -> tuple[str, ...]:
        """Stable names of active subterms."""

        if self.relaxation:
            return ("relaxation",)
        return ()


@dataclass(frozen=True)
class CollisionPlan:
    """Explicit selection of collision subterms and input names."""

    include_relaxation: bool = True
    target_name: str = "collision_target"
    frequency_name: str = "collision_frequency"

    @classmethod
    def from_inputs(cls, _inputs: KineticTermInputs) -> CollisionPlan:
        """Build the transitional default collision plan."""

        return cls()

    @property
    def subterms(self) -> CollisionSubterms:
        """Subterm flags implied by this plan."""

        return CollisionSubterms(
            relaxation=self.include_relaxation,
            communication=self.communication,
        )

    @property
    def communication(self) -> CommunicationPlan:
        """Communication required by enabled collision subterms."""

        if not self.include_relaxation:
            return CommunicationPlan()
        reduction = _communication_reduction(self.target_name)
        if reduction is None:
            return CommunicationPlan()
        axis, operation = reduction
        return CommunicationPlan((requires_reduction(axis, operation=operation),))


@dataclass(frozen=True)
class CollisionDiagnostics:
    """Diagnostics for the migrated collision RHS slice."""

    subterms: CollisionSubterms
    math_ops: tuple[str, ...]
    target_name: str
    frequency_name: str


def _communication_reduction(name: str) -> tuple[str, ReductionOp] | None:
    prefix = "communication:"
    if not name.startswith(prefix):
        return None
    parts = name[len(prefix) :].split(":")
    if len(parts) != 2:
        raise ValueError("communication reduction names must be communication:<axis>:<op>")
    axis, operation = parts
    if operation not in ("sum", "max", "min"):
        raise ValueError("invalid communication reduction operation")
    return axis, operation
