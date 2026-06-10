"""Lower communication requirements to backend action declarations."""

from __future__ import annotations

from genejax_refactor.backend.types import LoweredCommunicationAction
from genejax_refactor.sharding import (
    CommunicationPlan,
    GatherRequirement,
    HaloRequirement,
    ReductionRequirement,
)


def lower_communication_plan(
    plan: CommunicationPlan,
) -> tuple[LoweredCommunicationAction, ...]:
    """Lower backend-neutral requirements into action records."""

    return tuple(_lower_requirement(requirement) for requirement in plan.requirements)


def _lower_requirement(requirement) -> LoweredCommunicationAction:
    if isinstance(requirement, HaloRequirement):
        return LoweredCommunicationAction(
            kind="halo_exchange",
            axis=requirement.axis,
            payload=(
                ("width", requirement.width),
                ("boundary", requirement.boundary),
            ),
        )
    if isinstance(requirement, ReductionRequirement):
        return LoweredCommunicationAction(
            kind="reduction",
            axis=requirement.axis,
            payload=(("operation", requirement.operation),),
        )
    if isinstance(requirement, GatherRequirement):
        return LoweredCommunicationAction(
            kind="gather",
            axis=requirement.axis,
            payload=(("target", requirement.target),),
        )
    raise TypeError(f"unsupported communication requirement: {type(requirement).__name__}")
