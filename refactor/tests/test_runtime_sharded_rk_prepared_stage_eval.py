from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from genejax_refactor.field_solver import FieldSolverPlacement
from genejax_refactor.field_solver.stage import (
    EquationSolveDiagnostics,
    FieldSolveDiagnostics,
    FieldSolveOutputs,
)
from genejax_refactor.kinetic.terms.collision import CollisionPlan
from genejax_refactor.kinetic.terms.induction import InductionPlan
from genejax_refactor.kinetic.terms.static_vlasov import StaticVlasovPlan
from genejax_refactor.model import StaticModel
from genejax_refactor.numerics.time_integration import CLASSICAL_RK4_STEPPER
from genejax_refactor.runtime import (
    RuntimePlan,
    prepare_execution,
    prepare_runtime_plan,
    step_sharded_kinetic_field_rk,
)
from genejax_refactor.sharding import AxisShardingSpec, ProcessInfo, ShardingSpec
from genejax_refactor.state import DynamicState, StateAllocationSpec, allocate_dynamic_state
from genejax_refactor.timestep.stage import evaluate_kinetic_field_stage


@pytest.mark.parametrize("phi_size", [8, 11])
def test_prepared_sharded_rk4_real_stage_orchestration_matches_reference(phi_size: int) -> None:
    axis_sizes = _axis_sizes(phi_size)
    state = DynamicState(
        time=0.0,
        step=0,
        distribution=np.linspace(-1.0, 1.0, phi_size).reshape((phi_size, 1, 1, 1, 1)),
    )
    plan = _runtime_plan()

    sharded = _run_prepared_stage_reference(plan, axis_sizes, state)
    single = _run_single_reference(state, plan.dt)

    np.testing.assert_allclose(sharded.state.distribution, single.distribution)
    for record in sharded.stage_records:
        assert [action.kind for action in record.communication_report.required_actions] == [
            "gather",
            "gather",
        ]
        assert record.output.diagnostics.communication_plan.requirements
        assert record.output.fields.epar.shape == (phi_size, 1)


def _run_prepared_stage_reference(plan: RuntimePlan, axis_sizes, state: DynamicState):
    prepared_by_stage = {}

    def prepared_execution_builder(stage_state, stage_index: int, stage_time: float):
        prepared = tuple(
            prepare_execution(
                plan,
                axis_sizes,
                state=_rank_state(plan, axis_sizes, stage_state, process_info),
                process_info=process_info,
            )
            for process_info in (ProcessInfo(0, 2), ProcessInfo(1, 2))
        )
        prepared_by_stage[stage_index] = prepared
        return prepared

    def stage_evaluator(stage_state, communication):
        stage_inputs = _global_stage_inputs(
            prepared_by_stage[len(prepared_by_stage)][0].stage_inputs,
            communication.field_solver_input.payload,
            communication,
        )
        return evaluate_kinetic_field_stage(
            stage_inputs,
            static_plan=StaticVlasovPlan(include_vp_advection=True),
            collision_plan=CollisionPlan(),
            induction_plan=InductionPlan(),
            dfdvp=np.zeros_like(stage_state.distribution),
            ohm_builder=_fake_ohm_builder,
            field_solver=_fake_field_solver,
        )

    return step_sharded_kinetic_field_rk(
        state,
        t0=state.time,
        dt=plan.dt,
        prepared_execution_builder=prepared_execution_builder,
        stage_evaluator=stage_evaluator,
        state_update=_state_update,
    )


def _global_stage_inputs(base_inputs, global_distribution, communication):
    zero = np.zeros_like(global_distribution)
    ones = np.ones_like(global_distribution)
    static_inputs = replace(
        base_inputs.static_inputs,
        distribution=global_distribution,
        static_arrays={"vp": np.asarray([0.0]), "vp_advection": zero},
    )
    collision_inputs = replace(
        base_inputs.collision_inputs,
        distribution=global_distribution,
        static_arrays={"collision_target": global_distribution, "collision_frequency": zero},
    )
    induction_inputs = replace(
        base_inputs.induction_inputs,
        distribution=global_distribution,
        static_arrays={"epar_coefficient": ones},
    )
    return replace(
        base_inputs,
        distribution=global_distribution,
        static_inputs=static_inputs,
        collision_inputs=collision_inputs,
        induction_inputs=induction_inputs,
        applied_communication=communication,
    )


def _rank_state(
    plan: RuntimePlan,
    axis_sizes,
    stage_state: DynamicState,
    process_info: ProcessInfo,
) -> DynamicState:
    prepared_plan = prepare_runtime_plan(plan, axis_sizes, process_info=process_info)
    state = allocate_dynamic_state(
        prepared_plan.sharding_layout,
        time=stage_state.time,
        step=stage_state.step,
        spec=StateAllocationSpec(field_names=()),
    )
    phi_axis = prepared_plan.sharding_layout.axis("phi")
    distribution = replace(
        state.distribution,
        array=stage_state.distribution[phi_axis.local_start : phi_axis.local_end],
    )
    return replace(state, distribution=distribution)


def _fake_ohm_builder(distribution, pre_dynamic, ohm_arrays):
    return {"epar": _rhs(distribution)[:, 0, :, 0, 0]}


def _fake_field_solver(
    field_inputs,
    field_static,
    field_caches,
    *,
    ohm_inputs=None,
    policy=None,
    initial_guess=None,
    placement=None,
):
    epar = ohm_inputs["epar"]
    zeros = np.zeros_like(epar)
    diagnostics = FieldSolveDiagnostics(
        quasineutrality=_equation_diagnostics(),
        ampere=_equation_diagnostics(),
        ohm=_equation_diagnostics(),
        placement=placement,
    )
    return FieldSolveOutputs(phi=zeros, apar=zeros, bpar=zeros, epar=epar, diagnostics=diagnostics)


def _run_single_reference(state: DynamicState, dt: float):
    def term(t, stage_state, args, *, stage_index: int):
        return _rhs(stage_state.distribution), {"stage": stage_index}

    return CLASSICAL_RK4_STEPPER.step(
        term,
        state,
        t0=state.time,
        dt=dt,
        state_update=_state_update,
    ).state


def _runtime_plan() -> RuntimePlan:
    return RuntimePlan(
        static_model=StaticModel(
            field_solver_placement=FieldSolverPlacement(mode="delegated"),
        ),
        dt=0.125,
        sharding_spec=ShardingSpec((AxisShardingSpec("phi", parts=2),)),
    )


def _rhs(distribution):
    return -0.5 * distribution + np.mean(distribution)


def _state_update(state, derivative, scale, time):
    return replace(state, distribution=state.distribution + scale * derivative)


def _equation_diagnostics() -> EquationSolveDiagnostics:
    return EquationSolveDiagnostics(
        max_residual_norm=np.asarray(0.0),
        max_relative_residual=np.asarray(0.0),
        iterations=np.asarray(0),
    )


def _axis_sizes(phi_size: int) -> dict[str, int]:
    return {
        "phi": phi_size,
        "species": 1,
        "mesh": 1,
        "v_parallel": 1,
        "mu": 1,
    }
