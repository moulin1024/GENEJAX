"""Backend-neutral gyrokinetic plasma state records."""

from __future__ import annotations

from typing import Any, NamedTuple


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
    """Dynamic gyrokinetic state."""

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


def fields_from_plasma(state: PlasmaState) -> ElectromagneticFields:
    return state.fields


def with_fields(state: PlasmaState, fields: ElectromagneticFields) -> PlasmaState:
    return state._replace(fields=fields)


def with_distribution(state: PlasmaState, distribution) -> PlasmaState:
    if not isinstance(distribution, KineticDistribution):
        distribution = KineticDistribution(values=distribution)
    return state._replace(distribution=distribution)
