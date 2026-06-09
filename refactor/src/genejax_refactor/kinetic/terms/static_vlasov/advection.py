"""Static Vlasov advection subterms."""

from __future__ import annotations

from genejax_refactor.kinetic.terms.static_vlasov.coefficients import (
    build_static_vlasov_field_coefficient,
    required_static_array,
)
from genejax_refactor.kinetic.types import KineticTermInputs
from genejax_refactor.math_ops.stencils import (
    centered_periodic_derivative_4th,
    centered_vp_derivative_4th,
)


def static_vlasov_vp_advection(distribution, vp, vp_advection, *, dfdvp=None):
    """Return ``-vp_advection * d distribution / d vp``."""

    derivative = centered_vp_derivative_4th(distribution, vp) if dfdvp is None else dfdvp
    if derivative.shape != distribution.shape:
        raise ValueError(
            "dfdvp must have the same shape as distribution; "
            f"got {derivative.shape} and {distribution.shape}"
        )
    return -vp_advection * derivative


def static_vlasov_phi_advection(distribution, dphi, phi_advection, *, dfdphi=None):
    """Return ``-phi_advection * d distribution / d phi`` on the periodic phi axis."""

    derivative = (
        centered_periodic_derivative_4th(distribution, dphi, axis=0)
        if dfdphi is None
        else dfdphi
    )
    if derivative.shape != distribution.shape:
        raise ValueError(
            "dfdphi must have the same shape as distribution; "
            f"got {derivative.shape} and {distribution.shape}"
        )
    return -phi_advection * derivative


def static_vlasov_field_vp_advection(inputs: KineticTermInputs, field_name: str, *, dfdvp=None):
    """Return ``-interpolated(field_name) * d distribution / d vp``."""

    vp = required_static_array(inputs, "vp")
    coefficient = build_static_vlasov_field_coefficient(inputs, field_name)
    return static_vlasov_vp_advection(inputs.distribution, vp, coefficient, dfdvp=dfdvp)
