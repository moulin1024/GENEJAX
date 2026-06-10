"""Kinetic term communication declarations."""

from __future__ import annotations

from dataclasses import dataclass

from genejax_refactor.sharding.requirements import (
    CommunicationPlan,
    combine_requirements,
)


@dataclass(frozen=True)
class TermCommunication:
    """Communication requirements declared by kinetic term groups."""

    static_vlasov: CommunicationPlan = CommunicationPlan()
    collision: CommunicationPlan = CommunicationPlan()
    induction: CommunicationPlan = CommunicationPlan()

    @property
    def combined(self) -> CommunicationPlan:
        """Return one ordered communication plan."""

        return combine_requirements(
            self.static_vlasov,
            self.collision,
            self.induction,
        )


def combine_kinetic_term_communication(*items) -> CommunicationPlan:
    """Combine communication plans carried by kinetic term contracts."""

    plans = []
    for item in items:
        if isinstance(item, CommunicationPlan):
            plans.append(item)
        elif isinstance(item, TermCommunication):
            plans.append(item.combined)
        else:
            plans.append(item.communication)
    return combine_requirements(*plans)
