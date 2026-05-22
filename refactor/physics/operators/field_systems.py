"""Discrete field-equation systems assembled from physical source moments."""

from __future__ import annotations

from typing import Any, NamedTuple

from refactor.runtime.jax_backend.field_assembly import assemble_field_system_jax
from refactor.runtime.jax_backend.stage import field_xi_lambda_jax, ohm_system_for_stage_jax
from refactor.runtime.jax_backend.types import JaxStaticContext

from ..fields import MaxwellSources
from ..system import GyrokineticSystem, backend_static


SystemLike = GyrokineticSystem | JaxStaticContext


class LinearFieldSystem(NamedTuple):
    """Sparse linear system data and RHS for one field equation."""

    data: Any
    rhs: Any


class MaxwellFieldSystems(NamedTuple):
    """Quasineutrality and Ampere systems for one toroidal plane."""

    quasineutrality: LinearFieldSystem
    ampere: LinearFieldSystem


def field_equation_systems(
    sources: MaxwellSources,
    system: SystemLike,
    phi_index: int,
) -> MaxwellFieldSystems:
    """Return quasineutrality and Ampere systems for one toroidal plane."""

    static = backend_static(system)
    qn_xi, qn_lambda = field_xi_lambda_jax(static, equation="quasineutrality")
    amp_xi, amp_lambda = field_xi_lambda_jax(static, equation="ampere")
    qn_data, qn_rhs = assemble_field_system_jax(
        sources.quasineutrality_coefficient[phi_index],
        qn_xi,
        qn_lambda,
        sources.quasineutrality_rhs[phi_index],
        static,
    )
    amp_data, amp_rhs = assemble_field_system_jax(
        static.field_input_arrays["jacobian"],
        amp_xi,
        amp_lambda,
        sources.ampere_rhs[phi_index],
        static,
    )
    return MaxwellFieldSystems(
        quasineutrality=LinearFieldSystem(data=qn_data, rhs=qn_rhs),
        ampere=LinearFieldSystem(data=amp_data, rhs=amp_rhs),
    )


def quasineutrality_system(
    sources: MaxwellSources,
    system: SystemLike,
    phi_index: int,
) -> LinearFieldSystem:
    """Return the quasineutrality system for one toroidal plane."""

    return field_equation_systems(sources, system, phi_index).quasineutrality


def ampere_system(
    sources: MaxwellSources,
    system: SystemLike,
    phi_index: int,
) -> LinearFieldSystem:
    """Return the parallel Ampere system for one toroidal plane."""

    return field_equation_systems(sources, system, phi_index).ampere


def parallel_magnetic_perturbation(
    sources: MaxwellSources,
    system: SystemLike,
    phi_index: int,
):
    """Return B_parallel for one plane under the configured physics model."""

    import jax.numpy as jnp

    static = backend_static(system)
    if static.config["with_bpar"]:
        bpar = sources.parallel_magnetic_perturbation_rhs[phi_index]
        return bpar, {"solver": "copy_b_bpar", "max_abs": jnp.max(jnp.abs(bpar))}
    bpar = jnp.zeros_like(sources.parallel_magnetic_perturbation_rhs[phi_index])
    return bpar, {"solver": "disabled_by_with_bpar", "max_abs": 0.0}


def ohms_law_system(
    lambda_ohm,
    b_ohm,
    system: SystemLike,
    phi_index: int,
) -> LinearFieldSystem:
    """Return the discrete Ohm-law system for one toroidal plane."""

    data, rhs = ohm_system_for_stage_jax(
        lambda_ohm,
        b_ohm,
        backend_static(system),
        phi_index,
    )
    return LinearFieldSystem(data=data, rhs=rhs)
