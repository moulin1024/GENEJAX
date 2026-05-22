"""Mathematical plasma-state pytrees."""

from __future__ import annotations

from typing import Any, NamedTuple

from refactor.runtime.jax_backend.types import JaxState


class PlasmaState(NamedTuple):
    """Dynamic gyrokinetic state.

    Shapes:
    - ``distribution``: ``(n_phi, n_species, n_mesh, n_v_parallel, n_mu)``
    - fields: ``(n_phi, n_mesh)``
    """

    time: Any
    step_index: Any
    distribution: Any
    electrostatic_potential: Any
    parallel_vector_potential: Any
    parallel_magnetic_perturbation: Any


class ElectromagneticFields(NamedTuple):
    """Electromagnetic field variables solved from the kinetic state."""

    electrostatic_potential: Any
    parallel_vector_potential: Any
    parallel_magnetic_perturbation: Any


def plasma_from_jax_state(state: JaxState) -> PlasmaState:
    return PlasmaState(
        time=state.time,
        step_index=state.step_index,
        distribution=state.f,
        electrostatic_potential=state.phi,
        parallel_vector_potential=state.apar,
        parallel_magnetic_perturbation=state.bpar,
    )


def plasma_to_jax_state(state: PlasmaState) -> JaxState:
    return JaxState(
        time=state.time,
        step_index=state.step_index,
        phi=state.electrostatic_potential,
        apar=state.parallel_vector_potential,
        bpar=state.parallel_magnetic_perturbation,
        f=state.distribution,
    )


def fields_from_plasma(state: PlasmaState) -> ElectromagneticFields:
    return ElectromagneticFields(
        electrostatic_potential=state.electrostatic_potential,
        parallel_vector_potential=state.parallel_vector_potential,
        parallel_magnetic_perturbation=state.parallel_magnetic_perturbation,
    )


def with_fields(state: PlasmaState, fields: ElectromagneticFields) -> PlasmaState:
    return state._replace(
        electrostatic_potential=fields.electrostatic_potential,
        parallel_vector_potential=fields.parallel_vector_potential,
        parallel_magnetic_perturbation=fields.parallel_magnetic_perturbation,
    )


def with_distribution(state: PlasmaState, distribution) -> PlasmaState:
    return state._replace(distribution=distribution)
