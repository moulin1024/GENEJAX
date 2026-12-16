"""Dynamic induction term contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict

from genejax.kinetic.types import KineticTermRequest
from genejax.sharding.requirements import CommunicationPlan, requires_halo

INDUCTION_TERM = KineticTermRequest(
    name="induction",
    required_fields=("epar",),
    math_ops=("stencils",),
)


@dataclass(frozen=True)
class InductionSubterms:
    """Induction subterms included in one RHS contribution."""

    epar: bool = True
    communication: CommunicationPlan = CommunicationPlan()

    @property
    def names(self) -> tuple[str, ...]:
        """Stable names of active subterms."""

        if self.epar:
            return ("epar",)
        return ()


@dataclass(frozen=True)
class InductionPlan:
    """Explicit selection of dynamic induction subterms and input names."""

    include_epar: bool = True
    field_name: str = "epar"
    coefficient_name: str = "epar_coefficient"

    @property
    def subterms(self) -> InductionSubterms:
        """Subterm flags implied by this plan."""

        return InductionSubterms(epar=self.include_epar, communication=self.communication)

    @property
    def communication(self) -> CommunicationPlan:
        """Communication required by dynamic induction (4th-order vp derivative)."""

        if not self.include_epar:
            return CommunicationPlan()
        return CommunicationPlan((requires_halo("v_parallel", 2, boundary="none"),))


@dataclass(frozen=True)
class InductionDiagnostics:
    """Diagnostics for the migrated induction RHS slice."""

    subterms: InductionSubterms
    math_ops: tuple[str, ...]
    field_name: str
    coefficient_name: str


class InductionArrays(TypedDict):
    """Array slots used by the explicit parallel-electric-field kernel."""

    charge: Any
    mass: Any
    temp_scaling: Any
    is_compute: Any
    vp: Any
