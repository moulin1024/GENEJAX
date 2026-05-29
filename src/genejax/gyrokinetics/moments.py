"""Backend-neutral moment product records."""

from __future__ import annotations

from typing import Any, NamedTuple


class KineticMoments(NamedTuple):
    """Canonical kinetic moments of the distribution function."""

    density: Any
    parallel_flow: Any
    energy: Any
    charge_density: Any


class MaxwellMoments(NamedTuple):
    """Velocity-space moments used as Maxwell field-equation sources."""

    quasineutrality_coefficient: Any
    quasineutrality_rhs: Any
    ampere_rhs: Any
    parallel_magnetic_perturbation_rhs: Any


class OhmLawMoments(NamedTuple):
    """Moment buffers entering the discrete parallel Ohm-law equation."""

    lambda_parallel: Any
    rhs: Any
    dfdvp: Any | None = None


class CollisionMoments(NamedTuple):
    """BGK collision moments used to build collision parameters."""

    density: Any
    parallel_flow: Any
    temperature: Any
