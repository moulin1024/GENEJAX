"""Backend-neutral physics operator contracts (category Phys).

Each operator pairs mathematical intent with its declared communication support
``sigma`` in the join-semilattice ``(CommPlans, join, bottom)`` (book Ch. 4).
Execution variants (sharding, SPMD, windows, chunks, backend names) are
forbidden in operator names (Claim 4.1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from genejax.sharding.requirements import CommunicationPlan, combine_requirements

FORBIDDEN_EXECUTION_TOKENS: tuple[str, ...] = (
    "sharded",
    "spmd",
    "window",
    "chunk",
    "partition",
    "pinned",
    "device",
    "host",
    "jax",
    "gpu",
    "cpu",
    "tile",
)

_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def validate_operator_name(name: str) -> str:
    """Enforce Claim 4.1: operator names encode physical meaning only."""

    if not name or not name.strip():
        raise ValueError("operator name must be non-empty")
    tokens = {tok for tok in _TOKEN_SPLIT_RE.split(name.lower()) if tok}
    bad = sorted(tokens & set(FORBIDDEN_EXECUTION_TOKENS))
    if bad:
        raise ValueError(
            f"operator name {name!r} encodes forbidden execution variant token(s): {bad!r}"
        )
    return name


def plan_refines(lhs: CommunicationPlan, rhs: CommunicationPlan) -> bool:
    """Return whether ``lhs <= rhs`` in the communication-plan join-semilattice."""

    return set(lhs.requirements).issubset(set(rhs.requirements))


def join_communication(*plans: CommunicationPlan) -> CommunicationPlan:
    """Least upper bound ``join`` in ``(CommPlans, join, bottom)``."""

    if not plans:
        return CommunicationPlan()
    return combine_requirements(*plans)


@dataclass(frozen=True)
class OperatorSpec:
    """Backend-neutral mathematical specification of a physics operator."""

    name: str
    inputs: tuple[str, ...] = ("distribution",)
    outputs: tuple[str, ...] = ("dfdt",)
    communication: CommunicationPlan = field(default_factory=CommunicationPlan)
    math_ops: tuple[str, ...] = ()
    metadata: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        validate_operator_name(self.name)


@runtime_checkable
class PhysicsOperator(Protocol):
    """Morphism ``([[op]], sigma(op))`` in the backend-neutral category Phys."""

    @property
    def spec(self) -> OperatorSpec:
        """Return the operator's mathematical specification and support sigma."""

    @property
    def communication(self) -> CommunicationPlan:
        """Return the declared communication support ``sigma(op)``."""

    def evaluate(self, inputs: Any) -> Any:
        """Apply the operator's mathematical recipe to typed inputs."""
