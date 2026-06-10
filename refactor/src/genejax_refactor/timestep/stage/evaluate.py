"""Evaluate one coupled kinetic-field stage."""

from __future__ import annotations

from dataclasses import replace

from genejax_refactor.field_solver.ohm import build_ohm_inputs_from_kinetic_pre_dynamic
from genejax_refactor.field_solver.stage import solve_field_stage
from genejax_refactor.kinetic import (
    build_dynamic_kinetic_rhs,
    build_pre_dynamic_kinetic_rhs,
    combine_full_kinetic_terms,
)
from genejax_refactor.kinetic.terms.collision import CollisionPlan
from genejax_refactor.kinetic.terms.induction import InductionPlan
from genejax_refactor.kinetic.terms.static_vlasov import StaticVlasovPlan
from genejax_refactor.timestep.stage.communication import stage_communication_plan
from genejax_refactor.timestep.stage.types import (
    KineticFieldStageDiagnostics,
    KineticFieldStageInputs,
    KineticFieldStageOutputs,
)


def evaluate_kinetic_field_stage(
    inputs: KineticFieldStageInputs,
    *,
    static_plan: StaticVlasovPlan | None = None,
    collision_plan: CollisionPlan | None = None,
    induction_plan: InductionPlan | None = None,
    dfdvp=None,
    dfdphi=None,
    ohm_builder=build_ohm_inputs_from_kinetic_pre_dynamic,
    field_solver=solve_field_stage,
) -> KineticFieldStageOutputs:
    """Evaluate one coupled kinetic-field stage.

    The stage owns orchestration only. Kinetic terms, Ohm input construction,
    and field solves remain delegated to their package owners.
    """

    pre_dynamic = build_pre_dynamic_kinetic_rhs(
        inputs.static_inputs,
        inputs.collision_inputs,
        static_plan=static_plan,
        collision_plan=collision_plan,
        dfdvp=dfdvp,
        dfdphi=dfdphi,
    )
    ohm_inputs = ohm_builder(inputs.distribution, pre_dynamic, inputs.ohm_arrays)
    fields = field_solver(
        inputs.field_inputs,
        inputs.field_static,
        inputs.field_caches,
        ohm_inputs=ohm_inputs,
        policy=inputs.field_policy,
        initial_guess=inputs.field_initial_guess,
        placement=inputs.field_solver_placement,
    )
    induction_inputs = _with_epar_field(inputs.induction_inputs, fields.epar)
    dynamic = build_dynamic_kinetic_rhs(induction_inputs, induction_plan=induction_plan)
    full = combine_full_kinetic_terms(pre_dynamic, dynamic)
    return KineticFieldStageOutputs(
        pre_dynamic=pre_dynamic,
        ohm_inputs=ohm_inputs,
        fields=fields,
        dynamic=dynamic,
        full=full,
        diagnostics=KineticFieldStageDiagnostics(
            pre_dynamic=pre_dynamic.diagnostics,
            field_solve=fields.diagnostics,
            dynamic=dynamic.diagnostics,
            full=full.diagnostics,
            communication_plan=stage_communication_plan(inputs),
        ),
    )


def _with_epar_field(induction_inputs, epar):
    if epar is None:
        raise ValueError("field stage must provide epar for induction")
    fields = dict(induction_inputs.fields)
    fields["epar"] = epar
    return replace(induction_inputs, fields=fields)
