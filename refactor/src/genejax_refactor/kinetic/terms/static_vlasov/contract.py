"""Static Vlasov term contracts."""

from __future__ import annotations

from dataclasses import dataclass

from genejax_refactor.kinetic.types import KineticTermInputs, KineticTermRequest
from genejax_refactor.sharding.requirements import BoundaryMode, CommunicationPlan, requires_halo

STATIC_VLASOV_TERM = KineticTermRequest(
    name="static_vlasov",
    required_fields=("phi", "apar", "bpar"),
    math_ops=("stencils", "interpolation", "reductions"),
)


@dataclass(frozen=True)
class StaticVlasovSubterms:
    """Static Vlasov subterms included in one RHS contribution."""

    vp_advection: bool = True
    phi_advection: bool = False
    field_vp_advection: bool = False
    communication: CommunicationPlan = CommunicationPlan()

    @property
    def names(self) -> tuple[str, ...]:
        """Stable names of active subterms."""

        names = []
        if self.vp_advection:
            names.append("vp_advection")
        if self.phi_advection:
            names.append("phi_advection")
        if self.field_vp_advection:
            names.append("field_vp_advection")
        return tuple(names)


@dataclass(frozen=True)
class StaticVlasovPlan:
    """Explicit selection of static Vlasov subterms."""

    include_vp_advection: bool = True
    include_phi_advection: bool = False
    field_vp_advection_field: str | None = None
    phi_halo_width: int = 2
    phi_halo_boundary: BoundaryMode = "none"

    @classmethod
    def from_inputs(cls, inputs: KineticTermInputs) -> StaticVlasovPlan:
        """Build the transitional key-based plan from ``static_arrays``."""

        field_name = inputs.static_arrays.get("field_vp_advection_field")
        return cls(
            include_vp_advection=True,
            include_phi_advection=inputs.static_arrays.get("phi_advection") is not None,
            field_vp_advection_field=None if field_name is None else str(field_name),
        )

    @property
    def subterms(self) -> StaticVlasovSubterms:
        """Subterm flags implied by this plan."""

        return StaticVlasovSubterms(
            vp_advection=self.include_vp_advection,
            phi_advection=self.include_phi_advection,
            field_vp_advection=self.field_vp_advection_field is not None,
            communication=self.communication,
        )

    @property
    def communication(self) -> CommunicationPlan:
        """Communication required by enabled static Vlasov subterms."""

        if not self.include_phi_advection:
            return CommunicationPlan()
        return CommunicationPlan(
            (requires_halo("phi", self.phi_halo_width, boundary=self.phi_halo_boundary),)
        )


@dataclass(frozen=True)
class StaticVlasovDiagnostics:
    """Diagnostics for the migrated static Vlasov RHS slice."""

    subterms: StaticVlasovSubterms
    math_ops: tuple[str, ...]
    reused_dfdvp: bool = False
    reused_dfdphi: bool = False
