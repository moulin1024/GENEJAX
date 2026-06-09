"""Collision term contracts."""

from __future__ import annotations

from dataclasses import dataclass

from genejax_refactor.kinetic.types import KineticTermInputs, KineticTermRequest

COLLISION_TERM = KineticTermRequest(
    name="collision",
    required_fields=(),
    math_ops=("quadrature", "reductions"),
)


@dataclass(frozen=True)
class CollisionSubterms:
    """Collision subterms included in one RHS contribution."""

    relaxation: bool = True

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

        return CollisionSubterms(relaxation=self.include_relaxation)


@dataclass(frozen=True)
class CollisionDiagnostics:
    """Diagnostics for the migrated collision RHS slice."""

    subterms: CollisionSubterms
    math_ops: tuple[str, ...]
    target_name: str
    frequency_name: str
