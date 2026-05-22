"""Physics-layer field source types."""

from __future__ import annotations

from typing import Any, NamedTuple

from refactor.runtime.jax_backend.types import JaxFieldInputs


class MaxwellSources(NamedTuple):
    """Source moments for quasineutrality, Ampere, and B_parallel equations."""

    quasineutrality_coefficient: Any
    quasineutrality_rhs: Any
    ampere_rhs: Any
    parallel_magnetic_perturbation_rhs: Any


def maxwell_sources_from_backend(inputs: JaxFieldInputs) -> MaxwellSources:
    """Translate backend field input buffers to physics names."""

    return MaxwellSources(
        quasineutrality_coefficient=inputs.co_qn,
        quasineutrality_rhs=inputs.b_qn,
        ampere_rhs=inputs.b_amps_law,
        parallel_magnetic_perturbation_rhs=inputs.b_bpar,
    )
