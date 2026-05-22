"""Mathematical plasma-state pytrees."""

from __future__ import annotations

from typing import Any, NamedTuple

from refactor.runtime.jax_backend.types import JaxState


class KineticDistribution(NamedTuple):
    """Kinetic distribution function values.

    Shape: ``(n_phi, n_species, n_mesh, n_v_parallel, n_mu)``.
    """

    values: Any


class PlasmaFields(NamedTuple):
    """Electromagnetic field variables in the plasma state."""

    electrostatic_potential: Any
    parallel_vector_potential: Any
    parallel_magnetic_perturbation: Any


ElectromagneticFields = PlasmaFields


class PlasmaState(NamedTuple):
    """Dynamic gyrokinetic state.

    Shapes:
    - ``distribution.values``: ``(n_phi, n_species, n_mesh, n_v_parallel, n_mu)``
    - fields: ``(n_phi, n_mesh)``
    """

    time: Any
    step_index: Any
    distribution: KineticDistribution
    fields: PlasmaFields

    @property
    def electrostatic_potential(self):
        return self.fields.electrostatic_potential

    @property
    def parallel_vector_potential(self):
        return self.fields.parallel_vector_potential

    @property
    def parallel_magnetic_perturbation(self):
        return self.fields.parallel_magnetic_perturbation


def plasma_from_jax_state(state: JaxState) -> PlasmaState:
    return PlasmaState(
        time=state.time,
        step_index=state.step_index,
        distribution=KineticDistribution(values=state.f),
        fields=PlasmaFields(
            electrostatic_potential=state.phi,
            parallel_vector_potential=state.apar,
            parallel_magnetic_perturbation=state.bpar,
        ),
    )


def plasma_to_jax_state(state: PlasmaState) -> JaxState:
    return JaxState(
        time=state.time,
        step_index=state.step_index,
        phi=state.electrostatic_potential,
        apar=state.parallel_vector_potential,
        bpar=state.parallel_magnetic_perturbation,
        f=state.distribution.values,
    )


def fields_from_plasma(state: PlasmaState) -> ElectromagneticFields:
    return state.fields


def with_fields(state: PlasmaState, fields: ElectromagneticFields) -> PlasmaState:
    return state._replace(fields=fields)


def with_distribution(state: PlasmaState, distribution) -> PlasmaState:
    if not isinstance(distribution, KineticDistribution):
        distribution = KineticDistribution(values=distribution)
    return state._replace(distribution=distribution)
