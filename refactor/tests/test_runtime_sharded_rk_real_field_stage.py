from __future__ import annotations

from dataclasses import replace

import numpy as np

from genejax_refactor.field_solver import FieldSolverPlacement
from genejax_refactor.field_solver.equations import build_field_equation_caches
from genejax_refactor.field_solver.hierarchy import jaxify_hierarchy, make_static_from_levels
from genejax_refactor.field_solver.inputs import MaxwellFieldInputs
from genejax_refactor.field_solver.stage import GMGPolicy
from genejax_refactor.field_solver.validation.annulus_mms import (
    AnnulusMMSConfig,
    build_annulus_hierarchy,
    coefficient_values,
)
from genejax_refactor.kinetic.terms.collision import CollisionPlan
from genejax_refactor.kinetic.terms.induction import InductionPlan
from genejax_refactor.kinetic.terms.static_vlasov import StaticVlasovPlan
from genejax_refactor.model import StaticModel
from genejax_refactor.runtime import (
    RuntimePlan,
    prepare_execution,
    prepare_runtime_plan,
    step_sharded_kinetic_field_rk,
)
from genejax_refactor.sharding import AxisShardingSpec, ProcessInfo, ShardingSpec
from genejax_refactor.state import DynamicState, StateAllocationSpec, allocate_dynamic_state
from genejax_refactor.timestep import StageInputOverlays
from genejax_refactor.timestep.stage import evaluate_kinetic_field_stage


def test_sharded_rk4_runs_real_field_stage_smoke() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    fixture = _field_fixture(n_phi=2, n_vp=4, n_mu=2, jnp=jnp)
    axis_sizes = _axis_sizes(fixture["n_points"], n_vp=4, n_mu=2)
    distribution = jnp.ones((2, 1, fixture["n_points"], 4, 2), dtype=jnp.float64)
    state = DynamicState(time=0.0, step=0, distribution=distribution)
    plan = _runtime_plan(fixture)

    result = _run_sharded_real_field_stage(plan, axis_sizes, state)

    assert len(result.stage_records) == 4
    assert np.all(np.isfinite(np.asarray(result.state.distribution)))
    for record in result.stage_records:
        assert [action.kind for action in record.communication_report.required_actions] == [
            "gather",
            "gather",
        ]
        assert record.output.fields.epar is not None
        assert record.output.fields.diagnostics.ohm is not None
        assert np.all(np.isfinite(np.asarray(record.output.fields.epar)))
        assert np.all(np.asarray(record.output.fields.diagnostics.ohm.iterations) <= 40)


def test_sharded_rk4_real_field_stage_with_collision_relaxation() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    fixture = _field_fixture(n_phi=2, n_vp=4, n_mu=2, jnp=jnp)
    axis_sizes = _axis_sizes(fixture["n_points"], n_vp=4, n_mu=2)
    distribution = jnp.ones((2, 1, fixture["n_points"], 4, 2), dtype=jnp.float64)
    state = DynamicState(time=0.0, step=0, distribution=distribution)
    result = _run_sharded_real_field_stage(
        _runtime_plan(fixture),
        axis_sizes,
        state,
        collision_target_offset=0.25,
        collision_frequency=0.5,
    )

    assert len(result.stage_records) == 4
    assert np.all(np.isfinite(np.asarray(result.state.distribution)))
    for record in result.stage_records:
        output = record.output
        expected_collision = np.ones_like(np.asarray(output.pre_dynamic.collision)) * 0.125
        np.testing.assert_allclose(np.asarray(output.pre_dynamic.collision), expected_collision)
        np.testing.assert_allclose(
            np.asarray(output.pre_dynamic.pre_dynamic),
            np.asarray(output.pre_dynamic.static + output.pre_dynamic.collision),
        )
        np.testing.assert_allclose(
            np.asarray(output.full.total),
            np.asarray(output.pre_dynamic.pre_dynamic + output.dynamic.dynamic),
        )
        assert np.any(np.asarray(output.pre_dynamic.collision) != 0.0)
        assert output.fields.diagnostics.ohm is not None


def test_sharded_rk4_real_field_stage_with_static_vlasov_vp_advection() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    fixture = _field_fixture(n_phi=2, n_vp=4, n_mu=2, jnp=jnp)
    axis_sizes = _axis_sizes(fixture["n_points"], n_vp=4, n_mu=2)
    distribution = jnp.ones((2, 1, fixture["n_points"], 4, 2), dtype=jnp.float64)
    state = DynamicState(time=0.0, step=0, distribution=distribution)
    result = _run_sharded_real_field_stage(
        _runtime_plan(fixture),
        axis_sizes,
        state,
        vp_advection=0.25,
        dfdvp_value=2.0,
    )

    assert len(result.stage_records) == 4
    assert np.all(np.isfinite(np.asarray(result.state.distribution)))
    for record in result.stage_records:
        output = record.output
        expected_static = np.ones_like(np.asarray(output.pre_dynamic.static)) * -0.5
        np.testing.assert_allclose(np.asarray(output.pre_dynamic.static), expected_static)
        np.testing.assert_allclose(
            np.asarray(output.pre_dynamic.pre_dynamic),
            np.asarray(output.pre_dynamic.static + output.pre_dynamic.collision),
        )
        np.testing.assert_allclose(
            np.asarray(output.full.total),
            np.asarray(output.pre_dynamic.pre_dynamic + output.dynamic.dynamic),
        )
        assert np.any(np.asarray(output.pre_dynamic.static) != 0.0)
        assert output.fields.diagnostics.ohm is not None


def test_sharded_rk4_real_field_stage_with_static_vlasov_phi_advection_halo() -> None:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    fixture = _field_fixture(n_phi=2, n_vp=4, n_mu=2, jnp=jnp)
    axis_sizes = _axis_sizes(fixture["n_points"], n_vp=4, n_mu=2)
    distribution = jnp.ones((2, 1, fixture["n_points"], 4, 2), dtype=jnp.float64)
    state = DynamicState(time=0.0, step=0, distribution=distribution)
    result = _run_sharded_real_field_stage(
        _runtime_plan(fixture),
        axis_sizes,
        state,
        static_plan=StaticVlasovPlan(
            include_vp_advection=True,
            include_phi_advection=True,
            phi_halo_width=2,
            phi_halo_boundary="none",
        ),
        phi_advection=0.25,
        dfdphi_value=3.0,
        require_static_halo_consumption=True,
    )

    assert len(result.stage_records) == 4
    assert np.all(np.isfinite(np.asarray(result.state.distribution)))
    for record in result.stage_records:
        output = record.output
        report = record.communication_report
        assert [action.kind for action in report.required_actions] == [
            "halo_exchange",
            "gather",
            "gather",
        ]
        assert dict(report.required_actions[0].payload)["width"] == 2
        assert dict(report.required_actions[0].payload)["boundary"] == "none"
        assert len(record.communication.halo_distribution_by_rank) == 2
        assert [lowered.local_shape for _, lowered in record.communication.halo_distribution_by_rank] == [
            distribution.shape,
            distribution.shape,
        ]
        expected_static = np.ones_like(np.asarray(output.pre_dynamic.static)) * -0.75
        np.testing.assert_allclose(np.asarray(output.pre_dynamic.static), expected_static)
        np.testing.assert_allclose(
            np.asarray(output.pre_dynamic.pre_dynamic),
            np.asarray(output.pre_dynamic.static + output.pre_dynamic.collision),
        )
        np.testing.assert_allclose(
            np.asarray(output.full.total),
            np.asarray(output.pre_dynamic.pre_dynamic + output.dynamic.dynamic),
        )
        assert np.any(np.asarray(output.pre_dynamic.static) != 0.0)
        assert output.fields.diagnostics.ohm is not None


def _run_sharded_real_field_stage(
    plan: RuntimePlan,
    axis_sizes,
    state: DynamicState,
    *,
    static_plan: StaticVlasovPlan | None = None,
    collision_target_offset: float = 0.0,
    collision_frequency: float = 0.0,
    vp_advection: float = 0.0,
    dfdvp_value: float = 0.0,
    phi_advection: float = 0.0,
    dfdphi_value: float = 0.0,
    require_static_halo_consumption: bool = False,
):
    static_plan = StaticVlasovPlan(include_vp_advection=True) if static_plan is None else static_plan
    prepared_by_stage = {}

    def prepared_execution_builder(stage_state, stage_index: int, stage_time: float):
        prepared = tuple(
            prepare_execution(
                plan,
                axis_sizes,
                state=_rank_state(plan, axis_sizes, stage_state, process_info),
                process_info=process_info,
                overlays=StageInputOverlays(static_vlasov_plan=static_plan),
            )
            for process_info in (ProcessInfo(0, 2), ProcessInfo(1, 2))
        )
        prepared_by_stage[stage_index] = prepared
        return prepared

    def stage_evaluator(stage_state, communication):
        static_distribution = None
        if require_static_halo_consumption:
            static_distribution = _halo_distribution_for_rank(communication, rank=0)
        stage_inputs = _global_stage_inputs(
            prepared_by_stage[len(prepared_by_stage)][0].stage_inputs,
            communication.field_solver_input.payload,
            communication,
            collision_target_offset=collision_target_offset,
            collision_frequency=collision_frequency,
            vp_advection=vp_advection,
            phi_advection=phi_advection,
            static_distribution=static_distribution,
        )
        if require_static_halo_consumption:
            assert stage_inputs.static_inputs.distribution is static_distribution
        return evaluate_kinetic_field_stage(
            stage_inputs,
            static_plan=static_plan,
            collision_plan=CollisionPlan(),
            induction_plan=InductionPlan(),
            dfdvp=np.ones_like(np.asarray(stage_state.distribution)) * dfdvp_value,
            dfdphi=np.ones_like(np.asarray(stage_state.distribution)) * dfdphi_value,
        )

    return step_sharded_kinetic_field_rk(
        state,
        t0=state.time,
        dt=plan.dt,
        prepared_execution_builder=prepared_execution_builder,
        stage_evaluator=stage_evaluator,
        state_update=_state_update,
    )


def _global_stage_inputs(
    base_inputs,
    global_distribution,
    communication,
    *,
    collision_target_offset: float,
    collision_frequency: float,
    vp_advection: float,
    phi_advection: float,
    static_distribution=None,
):
    import jax.numpy as jnp

    distribution = jnp.asarray(global_distribution)
    static_distribution = distribution if static_distribution is None else static_distribution
    static_inputs = replace(
        base_inputs.static_inputs,
        distribution=static_distribution,
        static_arrays={
            "vp": base_inputs.ohm_arrays["vp"],
            "vp_advection": jnp.ones_like(distribution) * vp_advection,
            "dphi": jnp.asarray(1.0, dtype=distribution.dtype),
            "phi_advection": jnp.ones_like(distribution) * phi_advection,
        },
    )
    collision_inputs = replace(
        base_inputs.collision_inputs,
        distribution=distribution,
        static_arrays={
            "collision_target": distribution + collision_target_offset,
            "collision_frequency": jnp.ones_like(distribution) * collision_frequency,
        },
    )
    induction_inputs = replace(
        base_inputs.induction_inputs,
        distribution=distribution,
        static_arrays={"epar_coefficient": jnp.ones_like(distribution) * -0.125},
    )
    return replace(
        base_inputs,
        distribution=distribution,
        static_inputs=static_inputs,
        collision_inputs=collision_inputs,
        induction_inputs=induction_inputs,
        applied_communication=communication,
    )


def _halo_distribution_for_rank(communication, *, rank: int):
    for process_index, lowered in communication.halo_distribution_by_rank:
        if process_index == rank:
            return lowered.payload
    raise AssertionError(f"missing halo-visible distribution for rank {rank}")


def _rank_state(plan: RuntimePlan, axis_sizes, stage_state: DynamicState, process_info: ProcessInfo):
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


def _field_fixture(*, n_phi: int, n_vp: int, n_mu: int, jnp):
    config = AnnulusMMSConfig(n=32, levels=3, maxiter=40, presweeps=3, postsweeps=3)
    host_levels = build_annulus_hierarchy(config)
    levels = jaxify_hierarchy(tuple(host_levels), jnp)
    field_static = make_static_from_levels(levels, jnp, presweeps=3, postsweeps=3, coarsest_sweeps=12)
    jacobian = jnp.asarray(coefficient_values(host_levels[0], config), dtype=jnp.float64)
    n_points = int(field_static.field_solver_arrays["n_points"])
    zero_field = jnp.zeros((n_phi, n_points), dtype=jnp.float64)
    not_in_target = jnp.ones_like(jacobian)
    return {
        "field_inputs": MaxwellFieldInputs(
            co_qn=jnp.broadcast_to(jacobian, (n_phi, n_points)),
            b_qn=zero_field,
            b_amps_law=zero_field,
            b_bpar=zero_field,
        ),
        "field_static": field_static,
        "field_caches": build_field_equation_caches(
            jacobian,
            not_in_target,
            field_static,
            rho_over_l=1.0,
        ),
        "ohm_arrays": _ohm_arrays(n_points=n_points, n_vp=n_vp, n_mu=n_mu, jnp=jnp),
        "field_policy": GMGPolicy(tol=1.0e-7, atol=1.0e-10, maxiter=40),
        "n_points": n_points,
    }


def _ohm_arrays(*, n_points: int, n_vp: int, n_mu: int, jnp):
    return {
        "lambda_prefactors": jnp.asarray([0.0], dtype=jnp.float64),
        "b_prefactors": jnp.asarray([1.0], dtype=jnp.float64),
        "prefac_bps": jnp.asarray([0.0], dtype=jnp.float64),
        "abs_b": jnp.ones((n_points,), dtype=jnp.float64),
        "curl_normb_y": jnp.zeros((n_points,), dtype=jnp.float64),
        "is_compute": jnp.ones((n_points,), dtype=jnp.float64),
        "not_in_target": jnp.ones((n_points,), dtype=jnp.float64),
        "vp": jnp.linspace(-1.0, 1.0, n_vp, dtype=jnp.float64),
        "vp_weights": jnp.ones((n_vp,), dtype=jnp.float64),
        "mu_weights": jnp.ones((n_mu,), dtype=jnp.float64),
    }


def _runtime_plan(fixture) -> RuntimePlan:
    return RuntimePlan(
        static_model=StaticModel(
            field_inputs_static=fixture["field_inputs"],
            field_static=fixture["field_static"],
            field_caches=fixture["field_caches"],
            ohm_arrays=fixture["ohm_arrays"],
            field_solver_placement=FieldSolverPlacement(mode="delegated"),
            policies={"field": fixture["field_policy"]},
        ),
        dt=0.05,
        sharding_spec=ShardingSpec((AxisShardingSpec("phi", parts=2),)),
    )


def _state_update(state, derivative, scale, time):
    return replace(state, distribution=state.distribution + scale * derivative)


def _axis_sizes(n_points: int, *, n_vp: int, n_mu: int) -> dict[str, int]:
    return {
        "phi": 2,
        "species": 1,
        "mesh": n_points,
        "v_parallel": n_vp,
        "mu": n_mu,
    }
