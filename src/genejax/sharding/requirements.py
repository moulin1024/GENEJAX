"""Backend-neutral communication requirement records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

BoundaryMode = Literal["periodic", "clamped", "none"]
ReductionOp = Literal["sum", "max", "min"]
GatherTarget = Literal["all", "process", "root"]


@dataclass(frozen=True)
class HaloRequirement:
    """Declare that an axis needs halo data."""

    axis: str
    width: int
    boundary: BoundaryMode = "periodic"

    def __post_init__(self) -> None:
        if self.width < 0:
            raise ValueError("halo width must be non-negative")
        if self.boundary not in ("periodic", "clamped", "none"):
            raise ValueError("invalid halo boundary mode")


@dataclass(frozen=True)
class ReductionRequirement:
    """Declare a named reduction across a partitioned axis."""

    axis: str
    operation: ReductionOp = "sum"

    def __post_init__(self) -> None:
        if self.operation not in ("sum", "max", "min"):
            raise ValueError("invalid reduction operation")


@dataclass(frozen=True)
class GatherRequirement:
    """Declare that an axis needs gather-style communication."""

    axis: str
    target: GatherTarget = "all"

    def __post_init__(self) -> None:
        if self.target not in ("all", "process", "root"):
            raise ValueError("invalid gather target")


CommunicationRequirement = HaloRequirement | ReductionRequirement | GatherRequirement


@dataclass(frozen=True)
class CommunicationPlan:
    """Ordered set of backend-neutral communication requirements."""

    requirements: tuple[CommunicationRequirement, ...] = ()


def requires_halo(
    axis: str,
    width: int,
    *,
    boundary: BoundaryMode = "periodic",
) -> HaloRequirement:
    """Create a halo requirement."""

    return HaloRequirement(axis=axis, width=width, boundary=boundary)


def requires_reduction(
    axis: str,
    *,
    operation: ReductionOp = "sum",
) -> ReductionRequirement:
    """Create a reduction requirement."""

    return ReductionRequirement(axis=axis, operation=operation)


def requires_gather(
    axis: str,
    *,
    target: GatherTarget = "all",
) -> GatherRequirement:
    """Create a gather requirement."""

    return GatherRequirement(axis=axis, target=target)


def combine_requirements(*plans_or_requirements) -> CommunicationPlan:
    """Combine plans and requirements while preserving first occurrence order."""

    requirements: list[CommunicationRequirement] = []
    seen = set()
    for item in plans_or_requirements:
        items = item.requirements if isinstance(item, CommunicationPlan) else (item,)
        for requirement in items:
            if requirement in seen:
                continue
            seen.add(requirement)
            requirements.append(requirement)
    return CommunicationPlan(tuple(requirements))
