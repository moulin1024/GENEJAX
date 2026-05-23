"""Physics-named moment products derived from the kinetic distribution."""

from __future__ import annotations

from typing import Any, NamedTuple

from refactor.execution.jax.types import JaxFieldInputs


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


def maxwell_moments_from_backend(inputs: JaxFieldInputs) -> MaxwellMoments:
    """Translate backend field input buffers to Maxwell moment names."""

    return MaxwellMoments(
        quasineutrality_coefficient=inputs.co_qn,
        quasineutrality_rhs=inputs.b_qn,
        ampere_rhs=inputs.b_amps_law,
        parallel_magnetic_perturbation_rhs=inputs.b_bpar,
    )


def ohm_law_moments_from_backend(lambda_parallel, rhs, dfdvp=None) -> OhmLawMoments:
    """Translate backend Ohm-law buffers to physics moment names."""

    return OhmLawMoments(lambda_parallel=lambda_parallel, rhs=rhs, dfdvp=dfdvp)


def collision_moments_from_backend(values) -> CollisionMoments:
    """Translate backend BGK moment stack to physics moment names.

    The backend layout is ``(n_phi, n_mesh, 3, n_species)`` with the middle
    moment axis ordered as density, flow, temperature.
    """

    return CollisionMoments(
        density=values[:, :, 0, :],
        parallel_flow=values[:, :, 1, :],
        temperature=values[:, :, 2, :],
    )
