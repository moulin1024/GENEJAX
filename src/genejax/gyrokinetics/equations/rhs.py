"""Gyrokinetic RHS equation composition."""

from __future__ import annotations

from typing import Any

from genejax.gyrokinetics.diagnostics import RhsDiagnostics
from ..operators import (
    inductive_parallel_acceleration,
    ohms_law_sources,
    pre_inductive_gyrokinetic_rhs,
)
from genejax.gyrokinetics.state import PlasmaState, with_fields
from genejax.gyrokinetics.system import GyrokineticSystem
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
    if solve_fields_before_rhs:
        state = with_fields(state, fields)

    pre_dynamic_df, pre_dynamic_metrics = pre_inductive_gyrokinetic_rhs(
        state,
        system,
        collision_context=collision_context,
        collect_metrics=False,
    )
    lambda_ohm, b_ohm, dfdvp = ohms_law_sources(
        state,
        pre_dynamic_df,
        system,
    )
    e_parallel, ohm_info = solve_parallel_electric_field(lambda_ohm, b_ohm, state, system)
    rhs, finish_metrics = inductive_parallel_acceleration(
        state,
        pre_dynamic_df,
        e_parallel,
        system,
        dfdvp=dfdvp,
        collect_metrics=False,
    )
    return rhs, RhsDiagnostics(
        field_equations=field_info,
        ohms_law=ohm_info,
        terms={**pre_dynamic_metrics, **finish_metrics},
    )
