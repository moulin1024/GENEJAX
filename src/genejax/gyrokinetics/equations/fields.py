"""Discrete field equations written in mathematical runtime terms."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from genejax.jax.types import JaxSolveDiagnostics

from genejax.gyrokinetics.diagnostics import EquationDiagnostics
from genejax.gyrokinetics.fields import MaxwellSources
from ..operators.field_systems import field_equation_requests, ohms_law_request, parallel_magnetic_perturbation
from ..operators.moments import maxwell_sources
from genejax.numerics.fields import solve_ampere, solve_ohms_law, solve_quasineutrality
from genejax.gyrokinetics.state import ElectromagneticFields, PlasmaState
from genejax.gyrokinetics.system import GyrokineticSystem


def solve_field_equations(
    state: PlasmaState,
    system: GyrokineticSystem,
    sources: MaxwellSources | None = None,
) -> tuple[ElectromagneticFields, EquationDiagnostics]:
    """Solve quasineutrality, Ampere, and optional B_parallel equations."""

    field_sources = maxwell_sources(state, system) if sources is None else sources
    n_phi = int(state.distribution.values.shape[0])

    def per_plane(phi_index):
        requests = field_equation_requests(field_sources, system, phi_index)
        phi, qn_info = solve_quasineutrality(requests.quasineutrality, system)
        apar, amp_info = solve_ampere(requests.ampere, system)
        bpar, bpar_info = parallel_magnetic_perturbation(field_sources, system, phi_index)
        return phi, apar, bpar, qn_info, amp_info, bpar_info

    phi_planes, apar_planes, bpar_planes, qn_infos, amp_infos, bpar_infos = jax.lax.map(
        per_plane,
        jnp.arange(n_phi, dtype=jnp.int32),
    )
    return (
        ElectromagneticFields(
            electrostatic_potential=phi_planes,
            parallel_vector_potential=apar_planes,
            parallel_magnetic_perturbation=bpar_planes,
        ),
        _compact_solver_info(
            "genejax.gyrokinetics.fields.diagnostics.v1",
            n_phi,
            (qn_infos, amp_infos, bpar_infos),
        ),
    )


def solve_parallel_electric_field(
    lambda_ohm,
    b_ohm,
    state: PlasmaState,
    system: GyrokineticSystem,
) -> tuple[Any, EquationDiagnostics]:
    """Solve the discrete Ohm-law system for E_parallel."""

    n_phi = int(state.distribution.values.shape[0])

    def per_plane(phi_index):
        request = ohms_law_request(lambda_ohm, b_ohm, system, phi_index)
        epar, solver_info = solve_ohms_law(request, system)
        return epar, solver_info

    epar_planes, solver_infos = jax.lax.map(
        per_plane,
        jnp.arange(n_phi, dtype=jnp.int32),
    )
    return epar_planes, _compact_solver_info(
        "genejax.gyrokinetics.ohms_law.diagnostics.v1",
        n_phi,
        (solver_infos,),
    )


def _compact_solver_info(
    schema: str,
    n_planes: int,
    stacked_infos: tuple[JaxSolveDiagnostics, ...],
) -> EquationDiagnostics:
    """Fold per-equation, per-plane diagnostics into one ``EquationDiagnostics``."""

    residual_norms = jnp.stack([info.max_residual_norm for info in stacked_infos])
    relative_residuals = jnp.stack([info.max_relative_residual for info in stacked_infos])
    return EquationDiagnostics(
        schema=schema,
        n_planes=n_planes,
        max_residual_norm=jnp.max(residual_norms),
        max_relative_residual=jnp.max(relative_residuals),
    )
