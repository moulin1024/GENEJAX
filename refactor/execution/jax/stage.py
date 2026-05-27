"""JAX RK4 stage building blocks."""

from __future__ import annotations

import jax.numpy as jnp

from .field_assembly import (
    assemble_field_operator_hierarchy_from_components,
    assemble_field_operator_hierarchy,
    assemble_field_operator,
    assemble_field_rhs,
    assemble_field_system,
    restrict_field_co_levels,
    restrict_field_inner_levels,
)
from .operators import (
    collision_rhs,
    dynamic_rhs,
    field_inputs,
    ohms_inputs,
    static_rhs,
)
from .mms import add_ohm_source, add_vlasov_sources, exact_boundary_rhs, exact_ghost_rhs
from .types import JaxState, JaxStaticContext


def compute_pre_dynamic_rhs(
    stage_state: JaxState,
    static: JaxStaticContext,
    collog,
    *,
    dfdvp=None,
    hyp_vp=None,
    collect_metrics: bool = False,
):
    """Return static+collision RHS and component diagnostics."""

    static_df = static_rhs(
        stage_state.f,
        stage_state.phi,
        stage_state.apar,
        stage_state.bpar,
        static,
        dfdvp=dfdvp,
        hyp_vp=hyp_vp,
    )
    collision_df = collision_rhs(stage_state.f, collog, static)
    metrics = {}
    if collect_metrics:
        metrics = {
            "static_max_abs": _max_abs(static_df),
            "collision_max_abs": _max_abs(collision_df),
        }
    rhs = static_df + collision_df
    if static.config.run_mms:
        rhs = add_vlasov_sources(rhs, static, stage_state.time)
    return rhs, metrics


def compute_ohm_buffers(
    stage_state: JaxState,
    pre_dynamic_df,
    static: JaxStaticContext,
    *,
    dfdvp=None,
):
    """Return Ohm-law lambda/RHS buffers for the current stage."""

    lambda_ohm, b_ohm = ohms_inputs(stage_state.f, pre_dynamic_df, static, dfdvp=dfdvp)
    if static.config.run_mms:
        b_ohm = add_ohm_source(b_ohm, static, stage_state.time)
    return lambda_ohm, b_ohm, dfdvp


def finish_rhs_with_epar(
    stage_state: JaxState,
    pre_dynamic_df,
    e_parallel,
    static: JaxStaticContext,
    *,
    dfdvp=None,
    collect_metrics: bool = False,
):
    """Add dynamic induction RHS after Ohm-law solve."""

    dynamic_df = dynamic_rhs(stage_state.f, e_parallel, static, dfdvp=dfdvp)
    rhs = pre_dynamic_df + dynamic_df
    metrics = {}
    if collect_metrics:
        metrics = {
            "dynamic_max_abs": _max_abs(dynamic_df),
            "rhs_max_abs": _max_abs(rhs),
        }
    return rhs, metrics


def field_systems_for_stage(field_inputs, static: JaxStaticContext, phi_index: int, *, time=None):
    """Assemble quasineutrality and Ampere systems for one plane."""

    qn_xi, qn_lambda = field_xi_lambda(static, equation="quasineutrality")
    amp_xi, amp_lambda = field_xi_lambda(static, equation="ampere")
    qn_boundary_rhs = None
    amp_boundary_rhs = None
    qn_ghost_rhs = None
    amp_ghost_rhs = None
    if static.config.run_mms:
        qn_boundary_rhs = exact_boundary_rhs(static, time, "phi")[phi_index]
        amp_boundary_rhs = exact_boundary_rhs(static, time, "apar")[phi_index]
        qn_ghost_rhs = exact_ghost_rhs(static, time, "phi")[phi_index]
        amp_ghost_rhs = exact_ghost_rhs(static, time, "apar")[phi_index]
    qn_data, qn_rhs = assemble_field_system(
        field_inputs.co_qn[phi_index],
        qn_xi,
        qn_lambda,
        field_inputs.b_qn[phi_index],
        static,
        boundary_rhs=qn_boundary_rhs,
        ghost_rhs=qn_ghost_rhs,
    )
    amp_data, amp_rhs = assemble_field_system(
        static.field_input_arrays["jacobian"],
        amp_xi,
        amp_lambda,
        field_inputs.b_amps_law[phi_index],
        static,
        boundary_rhs=amp_boundary_rhs,
        ghost_rhs=amp_ghost_rhs,
    )
    return qn_data, qn_rhs, amp_data, amp_rhs


def field_operators_for_stage(field_inputs, static: JaxStaticContext, phi_index: int, *, time=None):
    """Assemble matrix-free quasineutrality and Ampere operators for one plane."""

    qn_xi, qn_lambda = field_xi_lambda(static, equation="quasineutrality")
    amp_xi, amp_lambda = field_xi_lambda(static, equation="ampere")
    qn_boundary_rhs = None
    amp_boundary_rhs = None
    qn_ghost_rhs = None
    amp_ghost_rhs = None
    if static.config.run_mms:
        qn_boundary_rhs = exact_boundary_rhs(static, time, "phi")[phi_index]
        amp_boundary_rhs = exact_boundary_rhs(static, time, "apar")[phi_index]
        qn_ghost_rhs = exact_ghost_rhs(static, time, "phi")[phi_index]
        amp_ghost_rhs = exact_ghost_rhs(static, time, "apar")[phi_index]
    qn_coeffs, qn_rhs, qn_diag = assemble_field_operator(
        field_inputs.co_qn[phi_index],
        qn_xi,
        qn_lambda,
        field_inputs.b_qn[phi_index],
        static,
        boundary_rhs=qn_boundary_rhs,
        ghost_rhs=qn_ghost_rhs,
    )
    amp_coeffs, amp_rhs, amp_diag = assemble_field_operator(
        static.field_input_arrays["jacobian"],
        amp_xi,
        amp_lambda,
        field_inputs.b_amps_law[phi_index],
        static,
        boundary_rhs=amp_boundary_rhs,
        ghost_rhs=amp_ghost_rhs,
    )
    return qn_coeffs, qn_rhs, qn_diag, amp_coeffs, amp_rhs, amp_diag


def field_operator_hierarchies_for_stage(field_inputs, static: JaxStaticContext, phi_index: int, *, time=None):
    """Assemble matrix-free field operators and rediscretized GMG hierarchy levels."""

    qn_cache = static.field_solver_arrays["quasineutrality_static_hierarchy"]
    qn_boundary_rhs = None
    amp_boundary_rhs = None
    qn_ghost_rhs = None
    amp_ghost_rhs = None
    if static.config.run_mms:
        qn_boundary_rhs = exact_boundary_rhs(static, time, "phi")[phi_index]
        amp_boundary_rhs = exact_boundary_rhs(static, time, "apar")[phi_index]
        qn_ghost_rhs = exact_ghost_rhs(static, time, "phi")[phi_index]
        amp_ghost_rhs = exact_ghost_rhs(static, time, "apar")[phi_index]
    qn_coeffs, qn_rhs, qn_diag, qn_levels = assemble_field_operator_hierarchy_from_components(
        restrict_field_co_levels(field_inputs.co_qn[phi_index], static),
        qn_cache["xi_levels"],
        qn_cache["lambda_levels"],
        field_inputs.b_qn[phi_index],
        static,
        boundary_rhs=qn_boundary_rhs,
        ghost_rhs=qn_ghost_rhs,
    )
    amp_cache = static.field_solver_arrays["ampere_operator_hierarchy"]
    amp_coeffs = amp_cache["coeffs"]
    amp_diag = amp_cache["diag"]
    amp_levels = amp_cache["levels"]
    amp_rhs = assemble_field_rhs(
        field_inputs.b_amps_law[phi_index],
        static,
        boundary_rhs=amp_boundary_rhs,
        ghost_rhs=amp_ghost_rhs,
    )
    return qn_coeffs, qn_rhs, qn_diag, qn_levels, amp_coeffs, amp_rhs, amp_diag, amp_levels


def ohm_system_for_stage(lambda_ohm, b_ohm, static: JaxStaticContext, phi_index: int, *, time=None):
    """Assemble one Ohm-law system for one plane."""

    boundary_rhs = None
    ghost_rhs = None
    if static.config.run_mms:
        boundary_rhs = exact_boundary_rhs(static, time, "epar")[phi_index]
        ghost_rhs = exact_ghost_rhs(static, time, "epar")[phi_index]
    return assemble_field_system(
        static.field_input_arrays["jacobian"],
        ohms_xi(static),
        lambda_ohm[phi_index][static.field_solver_arrays["inner0"]],
        b_ohm[phi_index],
        static,
        boundary_rhs=boundary_rhs,
        ghost_rhs=ghost_rhs,
    )


def ohm_operator_for_stage(lambda_ohm, b_ohm, static: JaxStaticContext, phi_index: int, *, time=None):
    """Assemble one matrix-free Ohm-law operator for one plane."""

    boundary_rhs = None
    ghost_rhs = None
    if static.config.run_mms:
        boundary_rhs = exact_boundary_rhs(static, time, "epar")[phi_index]
        ghost_rhs = exact_ghost_rhs(static, time, "epar")[phi_index]
    return assemble_field_operator(
        static.field_input_arrays["jacobian"],
        ohms_xi(static),
        lambda_ohm[phi_index][static.field_solver_arrays["inner0"]],
        b_ohm[phi_index],
        static,
        boundary_rhs=boundary_rhs,
        ghost_rhs=ghost_rhs,
    )


def ohm_operator_hierarchy_for_stage(lambda_ohm, b_ohm, static: JaxStaticContext, phi_index: int, *, time=None):
    """Assemble one Ohm-law matrix-free operator with rediscretized GMG hierarchy."""

    cache = static.field_solver_arrays["ohm_static_hierarchy"]
    boundary_rhs = None
    ghost_rhs = None
    if static.config.run_mms:
        boundary_rhs = exact_boundary_rhs(static, time, "epar")[phi_index]
        ghost_rhs = exact_ghost_rhs(static, time, "epar")[phi_index]
    return assemble_field_operator_hierarchy_from_components(
        cache["co_levels"],
        cache["xi_levels"],
        restrict_field_inner_levels(lambda_ohm[phi_index][static.field_solver_arrays["inner0"]], static),
        b_ohm[phi_index],
        static,
        boundary_rhs=boundary_rhs,
        ghost_rhs=ghost_rhs,
    )


def field_xi_lambda(static: JaxStaticContext, *, equation: str):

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


def ohms_xi(static: JaxStaticContext):

    inner0 = static.field_solver_arrays["inner0"]
    jacobian_inner = static.field_input_arrays["jacobian"][inner0]
    not_in_target_inner = static.ohms_arrays["not_in_target"][inner0]
    target = not_in_target_inner != 1.0
    return jnp.where(
        target,
        0.0,
        static.static_prefactors["rho_over_l"] ** 2 / jacobian_inner,
    )


def _max_abs(value):

    return jnp.max(jnp.abs(value))
