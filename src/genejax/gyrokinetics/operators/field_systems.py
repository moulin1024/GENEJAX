"""Discrete field-equation requests assembled from physical source moments."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from genejax.jax.types import JaxSolveDiagnostics, JaxStaticContext

from genejax.gyrokinetics.field_equations import FieldEquationRequest, MaxwellFieldEquationRequests
from genejax.gyrokinetics.fields import MaxwellSources
from genejax.gyrokinetics.system import GyrokineticSystem
from genejax.jax.model_adapter import execution_static


SystemLike = GyrokineticSystem | JaxStaticContext


def field_equation_requests(
    sources: MaxwellSources,
    system: SystemLike,
    phi_index: int,
) -> MaxwellFieldEquationRequests:
    """Return quasineutrality and Ampere requests for one toroidal plane."""

    static = execution_static(system)
    qn_xi, qn_lambda = _field_xi_lambda(static, equation="quasineutrality")
    amp_xi, amp_lambda = _field_xi_lambda(static, equation="ampere")
    return MaxwellFieldEquationRequests(
        quasineutrality=FieldEquationRequest(
            equation="quasineutrality",
            unknown="phi",
            coefficient=sources.quasineutrality_coefficient[phi_index],
            xi=qn_xi,
            lambda_=qn_lambda,
            source=sources.quasineutrality_rhs[phi_index],
        ),
        ampere=FieldEquationRequest(
            equation="ampere",
            unknown="apar",
            coefficient=static.field_input_arrays["jacobian"],
            xi=amp_xi,
            lambda_=amp_lambda,
            source=sources.ampere_rhs[phi_index],
        ),
    )


def field_equation_systems(
    sources: MaxwellSources,
    system: SystemLike,
    phi_index: int,
) -> MaxwellFieldEquationRequests:
    """Compatibility alias for :func:`field_equation_requests`."""

    return field_equation_requests(sources, system, phi_index)


def quasineutrality_request(
    sources: MaxwellSources,
    system: SystemLike,
    phi_index: int,
) -> FieldEquationRequest:
    """Return the quasineutrality request for one toroidal plane."""

    return field_equation_requests(sources, system, phi_index).quasineutrality


def quasineutrality_system(
    sources: MaxwellSources,
    system: SystemLike,
    phi_index: int,
) -> FieldEquationRequest:
    """Compatibility alias for :func:`quasineutrality_request`."""

    return quasineutrality_request(sources, system, phi_index)


def ampere_request(
    sources: MaxwellSources,
    system: SystemLike,
    phi_index: int,
) -> FieldEquationRequest:
    """Return the parallel Ampere request for one toroidal plane."""

    return field_equation_requests(sources, system, phi_index).ampere


def ampere_system(
    sources: MaxwellSources,
    system: SystemLike,
    phi_index: int,
) -> FieldEquationRequest:
    """Compatibility alias for :func:`ampere_request`."""

    return ampere_request(sources, system, phi_index)


def parallel_magnetic_perturbation(
    sources: MaxwellSources,
    system: SystemLike,
    phi_index: int,
) -> tuple[Any, JaxSolveDiagnostics]:
    """Return B_parallel for one plane under the configured physics model."""

    static = execution_static(system)
    if static.config.with_bpar:
        bpar = sources.parallel_magnetic_perturbation_rhs[phi_index]
    else:
        bpar = jnp.zeros_like(sources.parallel_magnetic_perturbation_rhs[phi_index])
    zero = jnp.asarray(0.0, dtype=jnp.float64)
    return bpar, JaxSolveDiagnostics(
        max_residual_norm=zero,
        max_relative_residual=zero,
        iterations=jnp.asarray(0, dtype=jnp.int32),
    )


def ohms_law_request(
    lambda_ohm,
    b_ohm,
    system: SystemLike,
    phi_index: int,
) -> FieldEquationRequest:
    """Return the discrete Ohm-law request for one toroidal plane."""

    static = execution_static(system)
    inner0 = static.field_solver_arrays["inner0"]
    return FieldEquationRequest(
        equation="ohms_law",
        unknown="epar",
        coefficient=static.field_input_arrays["jacobian"],
        xi=_ohms_xi(static),
        lambda_=lambda_ohm[phi_index][inner0],
        source=b_ohm[phi_index],
    )


def ohms_law_system(
    lambda_ohm,
    b_ohm,
    system: SystemLike,
    phi_index: int,
) -> FieldEquationRequest:
    """Compatibility alias for :func:`ohms_law_request`."""

    return ohms_law_request(lambda_ohm, b_ohm, system, phi_index)


def _field_xi_lambda(static: JaxStaticContext, *, equation: str):

    inner0 = static.field_solver_arrays["inner0"]
    jacobian_inner = static.field_input_arrays["jacobian"][inner0]
    not_in_target_inner = static.ohms_arrays["not_in_target"][inner0]
    target = not_in_target_inner != 1.0
    if equation == "quasineutrality":
        xi_non_target = 1.0 / jacobian_inner
    elif equation == "ampere":
        xi_non_target = static.static_prefactors["rho_over_l"] ** 2 / jacobian_inner
    else:
        raise ValueError(f"unknown field equation: {equation!r}")
    xi = jnp.where(target, 0.0, xi_non_target)
    lambda_ = jnp.where(target, 1.0, 0.0)
    return xi, lambda_


def _ohms_xi(static: JaxStaticContext):

    inner0 = static.field_solver_arrays["inner0"]
    jacobian_inner = static.field_input_arrays["jacobian"][inner0]
    not_in_target_inner = static.ohms_arrays["not_in_target"][inner0]
    target = not_in_target_inner != 1.0
    return jnp.where(
        target,
        0.0,
        static.static_prefactors["rho_over_l"] ** 2 / jacobian_inner,
    )
