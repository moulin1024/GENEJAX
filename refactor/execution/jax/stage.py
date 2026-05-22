"""JAX RK4 stage building blocks."""

from __future__ import annotations

from .field_assembly import (
    assemble_field_operator_hierarchy_jax,
    assemble_field_operator_jax,
    assemble_field_system_jax,
)
from .operators import (
    collision_rhs_jax,
    dynamic_rhs_jax,
    field_inputs_jax,
    ohms_inputs_jax,
    static_rhs_jax,
)
from .types import JaxState, JaxStaticContext


def compute_pre_dynamic_rhs_jax(
    stage_state: JaxState,
    static: JaxStaticContext,
    collog,
    *,
    dfdvp=None,
    hyp_vp=None,
    collect_metrics: bool = False,
):
    """Return static+collision RHS and component diagnostics."""

    static_df = static_rhs_jax(
        stage_state.f,
        stage_state.phi,
        stage_state.apar,
        stage_state.bpar,
        static,
        dfdvp=dfdvp,
        hyp_vp=hyp_vp,
    )
    collision_df = collision_rhs_jax(stage_state.f, collog, static)
    metrics = {}
    if collect_metrics:
        metrics = {
            "static_max_abs": _max_abs(static_df),
            "collision_max_abs": _max_abs(collision_df),
        }
    return static_df + collision_df, metrics


def compute_ohm_buffers_jax(
    stage_state: JaxState,
    pre_dynamic_df,
    static: JaxStaticContext,
    *,
    dfdvp=None,
):
    """Return Ohm-law lambda/RHS buffers for the current stage."""

    lambda_ohm, b_ohm = ohms_inputs_jax(stage_state.f, pre_dynamic_df, static, dfdvp=dfdvp)
    return lambda_ohm, b_ohm, dfdvp


def finish_rhs_with_epar_jax(
    stage_state: JaxState,
    pre_dynamic_df,
    e_parallel,
    static: JaxStaticContext,
    *,
    dfdvp=None,
    collect_metrics: bool = False,
):
    """Add dynamic induction RHS after Ohm-law solve."""

    dynamic_df = dynamic_rhs_jax(stage_state.f, e_parallel, static, dfdvp=dfdvp)
    rhs = pre_dynamic_df + dynamic_df
    metrics = {}
    if collect_metrics:
        metrics = {
            "dynamic_max_abs": _max_abs(dynamic_df),
            "rhs_max_abs": _max_abs(rhs),
        }
    return rhs, metrics


def field_systems_for_stage_jax(field_inputs, static: JaxStaticContext, phi_index: int):
    """Assemble quasineutrality and Ampere systems for one plane."""

    qn_xi, qn_lambda = field_xi_lambda_jax(static, equation="quasineutrality")
    amp_xi, amp_lambda = field_xi_lambda_jax(static, equation="ampere")
    qn_data, qn_rhs = assemble_field_system_jax(
        field_inputs.co_qn[phi_index],
        qn_xi,
        qn_lambda,
        field_inputs.b_qn[phi_index],
        static,
    )
    amp_data, amp_rhs = assemble_field_system_jax(
        static.field_input_arrays["jacobian"],
        amp_xi,
        amp_lambda,
        field_inputs.b_amps_law[phi_index],
        static,
    )
    return qn_data, qn_rhs, amp_data, amp_rhs


def field_operators_for_stage_jax(field_inputs, static: JaxStaticContext, phi_index: int):
    """Assemble matrix-free quasineutrality and Ampere operators for one plane."""

    qn_xi, qn_lambda = field_xi_lambda_jax(static, equation="quasineutrality")
    amp_xi, amp_lambda = field_xi_lambda_jax(static, equation="ampere")
    qn_coeffs, qn_rhs, qn_diag = assemble_field_operator_jax(
        field_inputs.co_qn[phi_index],
        qn_xi,
        qn_lambda,
        field_inputs.b_qn[phi_index],
        static,
    )
    amp_coeffs, amp_rhs, amp_diag = assemble_field_operator_jax(
        static.field_input_arrays["jacobian"],
        amp_xi,
        amp_lambda,
        field_inputs.b_amps_law[phi_index],
        static,
    )
    return qn_coeffs, qn_rhs, qn_diag, amp_coeffs, amp_rhs, amp_diag


def field_operator_hierarchies_for_stage_jax(field_inputs, static: JaxStaticContext, phi_index: int):
    """Assemble matrix-free field operators and rediscretized GMG hierarchy levels."""

    qn_xi, qn_lambda = field_xi_lambda_jax(static, equation="quasineutrality")
    amp_xi, amp_lambda = field_xi_lambda_jax(static, equation="ampere")
    qn_coeffs, qn_rhs, qn_diag, qn_levels = assemble_field_operator_hierarchy_jax(
        field_inputs.co_qn[phi_index],
        qn_xi,
        qn_lambda,
        field_inputs.b_qn[phi_index],
        static,
    )
    amp_coeffs, amp_rhs, amp_diag, amp_levels = assemble_field_operator_hierarchy_jax(
        static.field_input_arrays["jacobian"],
        amp_xi,
        amp_lambda,
        field_inputs.b_amps_law[phi_index],
        static,
    )
    return qn_coeffs, qn_rhs, qn_diag, qn_levels, amp_coeffs, amp_rhs, amp_diag, amp_levels


def ohm_system_for_stage_jax(lambda_ohm, b_ohm, static: JaxStaticContext, phi_index: int):
    """Assemble one Ohm-law system for one plane."""

    return assemble_field_system_jax(
        static.field_input_arrays["jacobian"],
        ohms_xi_jax(static),
        lambda_ohm[phi_index][static.field_solver_arrays["inner0"]],
        b_ohm[phi_index],
        static,
    )


def ohm_operator_for_stage_jax(lambda_ohm, b_ohm, static: JaxStaticContext, phi_index: int):
    """Assemble one matrix-free Ohm-law operator for one plane."""

    return assemble_field_operator_jax(
        static.field_input_arrays["jacobian"],
        ohms_xi_jax(static),
        lambda_ohm[phi_index][static.field_solver_arrays["inner0"]],
        b_ohm[phi_index],
        static,
    )


def ohm_operator_hierarchy_for_stage_jax(lambda_ohm, b_ohm, static: JaxStaticContext, phi_index: int):
    """Assemble one Ohm-law matrix-free operator with rediscretized GMG hierarchy."""

    return assemble_field_operator_hierarchy_jax(
        static.field_input_arrays["jacobian"],
        ohms_xi_jax(static),
        lambda_ohm[phi_index][static.field_solver_arrays["inner0"]],
        b_ohm[phi_index],
        static,
    )


def field_xi_lambda_jax(static: JaxStaticContext, *, equation: str):
    import jax.numpy as jnp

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


def ohms_xi_jax(static: JaxStaticContext):
    import jax.numpy as jnp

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
    import jax.numpy as jnp

    return jnp.max(jnp.abs(value))
