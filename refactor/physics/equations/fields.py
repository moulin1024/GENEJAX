"""Discrete field equations written in mathematical runtime terms."""

from __future__ import annotations

from typing import Any

from ..diagnostics import EquationDiagnostics
from ..fields import MaxwellSources
from ..operators.field_systems import field_equation_systems, ohms_law_system, parallel_magnetic_perturbation
from ..operators.moments import maxwell_sources
from ..solvers.linear_fields import solve_ampere, solve_ohms_law, solve_quasineutrality
from ..state import ElectromagneticFields, PlasmaState
from ..system import GyrokineticSystem


def solve_field_equations(
    state: PlasmaState,
    system: GyrokineticSystem,
    sources: MaxwellSources | None = None,
) -> tuple[ElectromagneticFields, EquationDiagnostics]:
    """Solve quasineutrality, Ampere, and optional B_parallel equations."""

    import jax.numpy as jnp

    field_sources = maxwell_sources(state, system) if sources is None else sources
    phi_planes = []
    apar_planes = []
    bpar_planes = []
    infos = []
    for phi_index in range(int(state.distribution.values.shape[0])):
        systems = field_equation_systems(
            field_sources,
            system,
            phi_index,
        )
        phi, qn_info = solve_quasineutrality(systems.quasineutrality, system)
        apar, amp_info = solve_ampere(systems.ampere, system)
        bpar, bpar_info = parallel_magnetic_perturbation(field_sources, system, phi_index)
        phi_planes.append(phi)
        apar_planes.append(apar)
        bpar_planes.append(bpar)
        infos.append(
            {
                "schema": "genejax.physics.field_equations.v1",
                "quasineutrality": qn_info,
                "ampere": amp_info,
                "bpar": bpar_info,
            }
        )
    return (
        ElectromagneticFields(
            electrostatic_potential=jnp.stack(phi_planes, axis=0),
            parallel_vector_potential=jnp.stack(apar_planes, axis=0),
            parallel_magnetic_perturbation=jnp.stack(bpar_planes, axis=0),
        ),
        _compact_solver_info("genejax.physics.field_equations.diagnostics.v1", infos),
    )


def solve_parallel_electric_field(
    lambda_ohm,
    b_ohm,
    state: PlasmaState,
    system: GyrokineticSystem,
) -> tuple[Any, EquationDiagnostics]:
    """Solve the discrete Ohm-law system for E_parallel."""

    import jax.numpy as jnp

    epar_planes = []
    infos = []
    for phi_index in range(int(state.distribution.values.shape[0])):
        system_for_plane = ohms_law_system(lambda_ohm, b_ohm, system, phi_index)
        epar, solver_info = solve_ohms_law(system_for_plane, system)
        epar_planes.append(epar)
        infos.append(
            {
                "lambda_max_abs": jnp.max(jnp.abs(lambda_ohm[phi_index])),
                "b_max_abs": jnp.max(jnp.abs(b_ohm[phi_index])),
                "solver": solver_info,
            }
        )
    return jnp.stack(epar_planes, axis=0), _compact_solver_info("genejax.physics.ohms_law.diagnostics.v1", infos)


def _compact_solver_info(schema: str, infos: list[dict[str, Any]]) -> EquationDiagnostics:
    import jax.numpy as jnp

    return EquationDiagnostics(
        schema=schema,
        n_planes=len(infos),
        max_residual_norm=jnp.max(jnp.stack([_nested_scalar(info, "residual_norm") for info in infos])),
        max_relative_residual=jnp.max(jnp.stack([_nested_scalar(info, "relative_residual") for info in infos])),
        raw=infos,
    )


def _nested_scalar(value: Any, key: str):
    import jax.numpy as jnp

    if isinstance(value, dict):
        matches = [
            _nested_scalar(item, key)
            for item in value.values()
            if isinstance(item, dict)
        ]
        if key in value:
            matches.append(jnp.asarray(value[key], dtype=jnp.float64))
        if matches:
            return jnp.max(jnp.stack(matches))
    return jnp.asarray(0.0, dtype=jnp.float64)
