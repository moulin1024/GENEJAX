"""Backend-neutral field source records."""

from __future__ import annotations

from typing import Any, NamedTuple

from .moments import MaxwellMoments


class MaxwellSources(NamedTuple):
    """Source moments for quasineutrality, Ampere, and B_parallel equations."""

    quasineutrality_coefficient: Any
    quasineutrality_rhs: Any
    ampere_rhs: Any
    parallel_magnetic_perturbation_rhs: Any


def maxwell_sources_from_moments(moments: MaxwellMoments) -> MaxwellSources:
    """Expose Maxwell moments through the field-source facade."""

    return MaxwellSources(
        quasineutrality_coefficient=moments.quasineutrality_coefficient,
        quasineutrality_rhs=moments.quasineutrality_rhs,
        ampere_rhs=moments.ampere_rhs,
        parallel_magnetic_perturbation_rhs=moments.parallel_magnetic_perturbation_rhs,
    )
