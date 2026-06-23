"""Static Vlasov RHS builder."""

from __future__ import annotations

import jax.numpy as jnp

from genejax_refactor.kinetic.terms.static_vlasov.advection import (
    static_vlasov_field_vp_advection,
    static_vlasov_phi_advection,
    static_vlasov_vp_advection,
)
from genejax_refactor.kinetic.terms.static_vlasov.coefficients import required_static_array
from genejax_refactor.kinetic.terms.static_vlasov.contract import (
    StaticVlasovDiagnostics,
    StaticVlasovPlan,
)
from genejax_refactor.kinetic.types import KineticTermInputs, KineticTermResult


def build_static_vlasov_rhs(
    inputs: KineticTermInputs,
    *,
    plan: StaticVlasovPlan | None = None,
    dfdvp=None,
    hyp_vp=None,
    vp_halo=None,
    dfdphi=None,
) -> KineticTermResult:
    """Build the currently migrated static Vlasov RHS contribution."""

    plan = StaticVlasovPlan.from_inputs(inputs) if plan is None else plan
    if inputs.static_arrays.get("production_static_rhs"):
        if vp_halo is not None and "static_toroidal_kernel_with_vp_halo" in inputs.static_arrays:
            rhs = inputs.static_arrays["static_toroidal_kernel_with_vp_halo"](
                jnp.asarray(inputs.distribution, dtype=jnp.float64),
                jnp.asarray(inputs.fields["phi"], dtype=jnp.float64),
                jnp.asarray(inputs.fields["apar"], dtype=jnp.float64),
                jnp.asarray(inputs.fields["bpar"], dtype=jnp.float64),
                vp_halo,
                inputs.static_arrays["static_species_params"],
                inputs.static_arrays["static_arrays"],
                inputs.static_arrays["static_prefactors"],
            )
            reused_dfdvp = True
        elif dfdvp is not None and "static_toroidal_kernel_with_vp_terms" in inputs.static_arrays:
            hyp_vp = jnp.zeros_like(dfdvp) if hyp_vp is None else hyp_vp
            rhs = inputs.static_arrays["static_toroidal_kernel_with_vp_terms"](
                jnp.asarray(inputs.distribution, dtype=jnp.float64),
                jnp.asarray(inputs.fields["phi"], dtype=jnp.float64),
                jnp.asarray(inputs.fields["apar"], dtype=jnp.float64),
                jnp.asarray(inputs.fields["bpar"], dtype=jnp.float64),
                dfdvp,
                hyp_vp,
                inputs.static_arrays["static_species_params"],
                inputs.static_arrays["static_arrays"],
                inputs.static_arrays["static_prefactors"],
            )
            reused_dfdvp = True
        else:
            rhs = inputs.static_arrays["static_toroidal_kernel"](
                jnp.asarray(inputs.distribution, dtype=jnp.float64),
                jnp.asarray(inputs.fields["phi"], dtype=jnp.float64),
                jnp.asarray(inputs.fields["apar"], dtype=jnp.float64),
                jnp.asarray(inputs.fields["bpar"], dtype=jnp.float64),
                inputs.static_arrays["static_species_params"],
                inputs.static_arrays["static_arrays"],
                inputs.static_arrays["static_prefactors"],
            )
            reused_dfdvp = False
        return KineticTermResult(
            rhs=rhs,
            diagnostics=StaticVlasovDiagnostics(
                subterms=plan.subterms,
                math_ops=("production_static_toroidal_kernel",),
                reused_dfdvp=reused_dfdvp,
                reused_dfdphi=dfdphi is not None,
            ),
        )
    vp = required_static_array(inputs, "vp")
    rhs = None
    math_ops = []

    if plan.include_vp_advection:
        vp_advection = required_static_array(inputs, "vp_advection")
        rhs = static_vlasov_vp_advection(inputs.distribution, vp, vp_advection, dfdvp=dfdvp)
        math_ops.append("centered_vp_derivative_4th")

    if plan.include_phi_advection:
        phi_advection = required_static_array(inputs, "phi_advection")
        dphi = required_static_array(inputs, "dphi")
        rhs = _add_rhs(
            rhs,
            static_vlasov_phi_advection(
                inputs.distribution,
                dphi,
                phi_advection,
                dfdphi=dfdphi,
            ),
        )
        math_ops.append("centered_periodic_derivative_4th")

    if plan.field_vp_advection_field is not None:
        rhs = _add_rhs(
            rhs,
            static_vlasov_field_vp_advection(
                inputs,
                plan.field_vp_advection_field,
                dfdvp=dfdvp,
            ),
        )
        _append_once(math_ops, "centered_vp_derivative_4th")
        _append_once(math_ops, "weighted_gather_sum")

    if rhs is None:
        raise ValueError("static Vlasov plan must enable at least one subterm")

    return KineticTermResult(
        rhs=rhs,
        diagnostics=StaticVlasovDiagnostics(
            subterms=plan.subterms,
            math_ops=tuple(math_ops),
            reused_dfdvp=dfdvp is not None,
            reused_dfdphi=dfdphi is not None,
        ),
    )


def _append_once(values: list[str], value: str) -> None:
    if value not in values:
        values.append(value)


def _add_rhs(lhs, rhs):
    if lhs is None:
        return rhs
    return lhs + rhs
