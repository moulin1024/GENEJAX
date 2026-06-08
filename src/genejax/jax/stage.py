"""JAX RK4 stage building blocks."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from genejax.numerics.gmg_linear_solves import (
    compressed_fields_to_structured_tiles,
    structured_tiles_to_compressed_fields,
)

from .field_assembly import (
    assemble_field_operator,
    assemble_field_operator_hierarchy_from_components,
    assemble_field_rhs,
    assemble_field_system,
    field_operator_hierarchy_to_structured_tiles,
    field_operator_to_structured_tiles,
    restrict_field_co_levels,
    restrict_field_inner_levels,
)
from .operators import (
    centered_vp_terms_sharded_spmd,
    collision_rhs,
    collision_rhs_sharded_spmd,
    dynamic_rhs,
    dynamic_rhs_sharded_spmd,
    ohms_inputs,
    ohms_inputs_sharded_spmd,
    static_rhs,
    static_rhs_sharded_spmd,
)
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

    with jax.named_scope("static_vlasov_rhs"):
        static_df = static_rhs(
            stage_state.f,
            stage_state.phi,
            stage_state.apar,
            stage_state.bpar,
            static,
            dfdvp=dfdvp,
            hyp_vp=hyp_vp,
        )
    with jax.named_scope("collision_rhs"):
        collision_df = collision_rhs(stage_state.f, collog, static)
    metrics = {}
    if collect_metrics:
        metrics = {
            "static_max_abs": _max_abs(static_df),
            "collision_max_abs": _max_abs(collision_df),
        }
    with jax.named_scope("pre_dynamic_rhs_add"):
        pre_dynamic_df = static_df + collision_df
    return pre_dynamic_df, metrics


def compute_pre_dynamic_rhs_sharded_spmd(
    stage_state: JaxState,
    static: JaxStaticContext,
    collog,
    layout,
    *,
    dfdvp=None,
    hyp_vp=None,
    collision_moments=None,
    collect_metrics: bool = False,
):
    """Return static+collision RHS for sharded global arrays.

    The static Vlasov term is the only current stage term that needs phi
    neighbors, so it runs through the SPMD halo-exchange implementation.
    """

    mesh = getattr(layout, "mesh", layout)
    if int(getattr(mesh, "shape", {}).get("vp", 1)) > 1 and (dfdvp is None or hyp_vp is None):
        dfdvp, hyp_vp = centered_vp_terms_sharded_spmd(stage_state.f, static, layout)

    with jax.named_scope("static_vlasov_rhs_sharded"):
        static_df = static_rhs_sharded_spmd(
            stage_state.f,
            stage_state.phi,
            stage_state.apar,
            stage_state.bpar,
            static,
            layout,
            dfdvp=dfdvp,
            hyp_vp=hyp_vp,
        )
    with jax.named_scope("collision_rhs"):
        collision_df = collision_rhs_sharded_spmd(
            stage_state.f,
            collog,
            static,
            layout,
            moments=collision_moments,
        )
    metrics = {}
    if collect_metrics:
        metrics = {
            "static_max_abs": _max_abs(static_df),
            "collision_max_abs": _max_abs(collision_df),
        }
    with jax.named_scope("pre_dynamic_rhs_add"):
        pre_dynamic_df = static_df + collision_df
    return pre_dynamic_df, metrics


def compute_pre_dynamic_rhs_phi_sharded_spmd(
    stage_state: JaxState,
    static: JaxStaticContext,
    collog,
    mesh,
    *,
    dfdvp=None,
    hyp_vp=None,
    collect_metrics: bool = False,
):
    """Return static+collision RHS for legacy phi-sharded global arrays."""

    return compute_pre_dynamic_rhs_sharded_spmd(
        stage_state,
        static,
        collog,
        mesh,
        dfdvp=dfdvp,
        hyp_vp=hyp_vp,
        collect_metrics=collect_metrics,
    )


def compute_ohm_buffers(
    stage_state: JaxState,
    pre_dynamic_df,
    static: JaxStaticContext,
    *,
    dfdvp=None,
):
    """Return Ohm-law lambda/RHS buffers for the current stage."""

    with jax.named_scope("ohms_inputs"):
        lambda_ohm, b_ohm = ohms_inputs(stage_state.f, pre_dynamic_df, static, dfdvp=dfdvp)
    return lambda_ohm, b_ohm, dfdvp


def compute_ohm_buffers_sharded_spmd(
    stage_state: JaxState,
    pre_dynamic_df,
    static: JaxStaticContext,
    layout,
    *,
    dfdvp=None,
):
    """Return Ohm-law buffers for sharded global arrays."""

    with jax.named_scope("ohms_inputs_sharded"):
        lambda_ohm, b_ohm = ohms_inputs_sharded_spmd(
            stage_state.f,
            pre_dynamic_df,
            static,
            layout,
            dfdvp=dfdvp,
        )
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

    with jax.named_scope("dynamic_induction_rhs"):
        dynamic_df = dynamic_rhs(stage_state.f, e_parallel, static, dfdvp=dfdvp)
    with jax.named_scope("rhs_add"):
        rhs = pre_dynamic_df + dynamic_df
    metrics = {}
    if collect_metrics:
        metrics = {
            "dynamic_max_abs": _max_abs(dynamic_df),
            "rhs_max_abs": _max_abs(rhs),
        }
    return rhs, metrics


def finish_rhs_with_epar_sharded_spmd(
    stage_state: JaxState,
    pre_dynamic_df,
    e_parallel,
    static: JaxStaticContext,
    layout,
    *,
    dfdvp=None,
    collect_metrics: bool = False,
):
    """Add dynamic induction RHS for sharded global arrays."""

    with jax.named_scope("dynamic_induction_rhs_sharded"):
        dynamic_df = dynamic_rhs_sharded_spmd(stage_state.f, e_parallel, static, layout, dfdvp=dfdvp)
    with jax.named_scope("rhs_add"):
        rhs = pre_dynamic_df + dynamic_df
    metrics = {}
    if collect_metrics:
        metrics = {
            "dynamic_max_abs": _max_abs(dynamic_df),
            "rhs_max_abs": _max_abs(rhs),
        }
    return rhs, metrics


def field_systems_for_stage(field_inputs, static: JaxStaticContext, phi_index: int):
    """Assemble quasineutrality and Ampere systems for one plane."""

    qn_data, qn_rhs = field_system_for_stage_equation(
        field_inputs,
        static,
        phi_index,
        equation="quasineutrality",
    )
    amp_data, amp_rhs = field_system_for_stage_equation(
        field_inputs,
        static,
        phi_index,
        equation="ampere",
    )
    return qn_data, qn_rhs, amp_data, amp_rhs


def field_system_for_stage_equation(
    field_inputs,
    static: JaxStaticContext,
    phi_index: int,
    *,
    equation: str,
):
    """Assemble one field equation system for one plane."""

    xi, lambda_plane = field_xi_lambda(static, equation=equation)
    if equation == "quasineutrality":
        return assemble_field_system(
            field_inputs.co_qn[phi_index],
            xi,
            lambda_plane,
            field_inputs.b_qn[phi_index],
            static,
        )
    if equation == "ampere":
        return assemble_field_system(
            static.field_input_arrays["jacobian"],
            xi,
            lambda_plane,
            field_inputs.b_amps_law[phi_index],
            static,
        )
    raise ValueError(f"unsupported field equation {equation!r}")


def field_operators_for_stage(field_inputs, static: JaxStaticContext, phi_index: int):
    """Assemble matrix-free quasineutrality and Ampere operators for one plane."""

    qn_coeffs, qn_rhs, qn_diag = field_operator_for_stage_equation(
        field_inputs,
        static,
        phi_index,
        equation="quasineutrality",
    )
    amp_coeffs, amp_rhs, amp_diag = field_operator_for_stage_equation(
        field_inputs,
        static,
        phi_index,
        equation="ampere",
    )
    return qn_coeffs, qn_rhs, qn_diag, amp_coeffs, amp_rhs, amp_diag


def field_operator_for_stage_equation(
    field_inputs,
    static: JaxStaticContext,
    phi_index: int,
    *,
    equation: str,
):
    """Assemble one matrix-free field operator for one plane."""

    xi, lambda_plane = field_xi_lambda(static, equation=equation)
    if equation == "quasineutrality":
        return assemble_field_operator(
            field_inputs.co_qn[phi_index],
            xi,
            lambda_plane,
            field_inputs.b_qn[phi_index],
            static,
        )
    if equation == "ampere":
        return assemble_field_operator(
            static.field_input_arrays["jacobian"],
            xi,
            lambda_plane,
            field_inputs.b_amps_law[phi_index],
            static,
        )
    raise ValueError(f"unsupported field equation {equation!r}")


def field_operator_hierarchies_for_stage(field_inputs, static: JaxStaticContext, phi_index: int):
    """Assemble matrix-free field operators and rediscretized GMG hierarchy levels."""

    qn_coeffs, qn_rhs, qn_diag, qn_levels = field_operator_hierarchy_for_stage_equation(
        field_inputs,
        static,
        phi_index,
        equation="quasineutrality",
    )
    amp_coeffs, amp_rhs, amp_diag, amp_levels = field_operator_hierarchy_for_stage_equation(
        field_inputs,
        static,
        phi_index,
        equation="ampere",
    )
    return qn_coeffs, qn_rhs, qn_diag, qn_levels, amp_coeffs, amp_rhs, amp_diag, amp_levels


def field_operator_hierarchy_for_stage_equation(
    field_inputs,
    static: JaxStaticContext,
    phi_index: int,
    *,
    equation: str,
):
    """Assemble one matrix-free field operator hierarchy for one plane."""

    if equation == "quasineutrality":
        qn_cache = static.field_solver_arrays["quasineutrality_static_hierarchy"]
        return assemble_field_operator_hierarchy_from_components(
            restrict_field_co_levels(field_inputs.co_qn[phi_index], static),
            qn_cache["xi_levels"],
            qn_cache["lambda_levels"],
            field_inputs.b_qn[phi_index],
            static,
        )
    if equation == "ampere":
        amp_cache = static.field_solver_arrays["ampere_operator_hierarchy"]
        amp_coeffs = amp_cache["coeffs"]
        amp_diag = amp_cache["diag"]
        amp_levels = amp_cache["levels"]
        amp_rhs = assemble_field_rhs(field_inputs.b_amps_law[phi_index], static)
        if _is_field_plane_structured(field_inputs.b_amps_law[phi_index], static):
            amp_coeffs, amp_diag = field_operator_to_structured_tiles(amp_coeffs, amp_diag, static)
            amp_levels = field_operator_hierarchy_to_structured_tiles(amp_levels, static)
        return amp_coeffs, amp_rhs, amp_diag, amp_levels
    raise ValueError(f"unsupported field equation {equation!r}")


def ohm_system_for_stage(lambda_ohm, b_ohm, static: JaxStaticContext, phi_index: int):
    """Assemble one Ohm-law system for one plane."""

    lambda_plane = _field_plane_to_compressed(lambda_ohm[phi_index], static)
    return assemble_field_system(
        static.field_input_arrays["jacobian"],
        ohms_xi(static),
        lambda_plane[static.field_solver_arrays["inner0"]],
        b_ohm[phi_index],
        static,
    )


def ohm_operator_for_stage(lambda_ohm, b_ohm, static: JaxStaticContext, phi_index: int):
    """Assemble one matrix-free Ohm-law operator for one plane."""

    lambda_plane = _field_plane_to_compressed(lambda_ohm[phi_index], static)
    return assemble_field_operator(
        static.field_input_arrays["jacobian"],
        ohms_xi(static),
        lambda_plane[static.field_solver_arrays["inner0"]],
        b_ohm[phi_index],
        static,
    )


def ohm_operator_hierarchy_for_stage(lambda_ohm, b_ohm, static: JaxStaticContext, phi_index: int):
    """Assemble one Ohm-law matrix-free operator with rediscretized GMG hierarchy."""

    cache = static.field_solver_arrays["ohm_static_hierarchy"]
    lambda_plane = lambda_ohm[phi_index]
    co_levels = cache["co_levels"]
    if _is_field_plane_structured(lambda_plane, static):
        co_levels = restrict_field_co_levels(
            compressed_fields_to_structured_tiles(static.field_input_arrays["jacobian"], static),
            static,
        )
    else:
        lambda_plane = _field_plane_to_compressed(lambda_plane, static)
        lambda_plane = lambda_plane[static.field_solver_arrays["inner0"]]
    return assemble_field_operator_hierarchy_from_components(
        co_levels,
        cache["xi_levels"],
        restrict_field_inner_levels(lambda_plane, static),
        b_ohm[phi_index],
        static,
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


def _field_plane_to_compressed(values, static: JaxStaticContext):
    levels = static.field_solver_arrays.get("gmg_hierarchy", ())
    if not levels or "structured" not in levels[0]:
        return values
    structured = levels[0]["structured"]
    if values.ndim >= 2 and values.shape[-2:] == (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
    ):
        return structured_tiles_to_compressed_fields(values[None, ...], static)[0]
    return values


def _is_field_plane_structured(values, static: JaxStaticContext) -> bool:
    levels = static.field_solver_arrays.get("gmg_hierarchy", ())
    if not levels or "structured" not in levels[0] or values.ndim < 2:
        return False
    structured = levels[0]["structured"]
    return values.shape[-2:] == (
        int(structured["shape_i"]),
        int(structured["shape_j"]),
    )
