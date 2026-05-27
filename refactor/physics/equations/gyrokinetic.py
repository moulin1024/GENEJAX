"""Discrete gyrokinetic equation in mathematical runtime terms."""

from __future__ import annotations

from typing import Any

from refactor.execution.jax.mms import exact_distribution, exact_fields, vp_terms_with_exact_ghosts

from ..diagnostics import RhsDiagnostics
from ..operators import (
    inductive_parallel_acceleration,
    ohms_law_sources,
    pre_inductive_gyrokinetic_rhs,
)
from ..state import PlasmaState, with_distribution, with_fields
from ..system import GyrokineticSystem, execution_static
from .fields import maxwell_sources, solve_field_equations, solve_parallel_electric_field


def gyrokinetic_rhs(
    state: PlasmaState,
    system: GyrokineticSystem,
    *,
    solve_fields_before_rhs: bool,
    collision_context=None,
) -> tuple[Any, RhsDiagnostics]:
    """Return df/dt for the GENEX-compatible discrete gyrokinetic equation."""

    field_sources = maxwell_sources(state, system)
    fields, field_info = solve_field_equations(state, system, field_sources)
    static = execution_static(system)
    if static.config.run_mms:
        mms_fields = exact_fields(static, state.time)
        state = with_fields(
            state,
            fields._replace(
                electrostatic_potential=mms_fields["phi"],
                parallel_vector_potential=mms_fields["apar"],
                parallel_magnetic_perturbation=mms_fields["bpar"],
            ),
        )
    elif solve_fields_before_rhs:
        state = with_fields(state, fields)

    mms_dfdvp = None
    mms_hyp_vp = None
    if static.config.run_mms:
        mms_dfdvp, mms_hyp_vp = vp_terms_with_exact_ghosts(state.distribution.values, static, state.time)

    pre_dynamic_df, pre_dynamic_metrics = pre_inductive_gyrokinetic_rhs(
        state,
        system,
        collision_context=collision_context,
        dfdvp=mms_dfdvp,
        hyp_vp=mms_hyp_vp,
        collect_metrics=False,
    )
    ohm_state = with_distribution(state, exact_distribution(static, state.time)) if static.config.run_mms else state
    ohm_dfdvp = vp_terms_with_exact_ghosts(ohm_state.distribution.values, static, state.time)[0] if static.config.run_mms else mms_dfdvp
    lambda_ohm, b_ohm, dfdvp = ohms_law_sources(
        ohm_state,
        pre_dynamic_df,
        system,
        dfdvp=ohm_dfdvp,
    )
    e_parallel, ohm_info = solve_parallel_electric_field(lambda_ohm, b_ohm, state, system)
    dynamic_e_parallel = exact_fields(static, state.time)["epar"] if static.config.run_mms else e_parallel
    rhs, finish_metrics = inductive_parallel_acceleration(
        state,
        pre_dynamic_df,
        dynamic_e_parallel,
        system,
        dfdvp=mms_dfdvp,
        collect_metrics=False,
    )
    return rhs, RhsDiagnostics(
        field_equations=field_info,
        ohms_law=ohm_info,
        terms={**pre_dynamic_metrics, **finish_metrics},
    )
