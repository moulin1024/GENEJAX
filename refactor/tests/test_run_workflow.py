from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from netCDF4 import Dataset

from genejax_refactor.field_solver.equations import (
    assemble_ampere_request,
    assemble_quasineutrality_request,
)
from genejax_refactor.field_solver.inputs import (
    MaxwellFieldInputs,
    OhmInputs,
    build_maxwell_field_inputs,
)
from genejax_refactor.field_solver.ohm import build_ohm_inputs_from_kinetic_pre_dynamic
from genejax_refactor.field_solver.stage.direct import solve_field_stage_direct
from genejax_refactor.kinetic.terms.collision import build_collision_rhs
from genejax_refactor.kinetic.terms.induction import build_induction_rhs
from genejax_refactor.kinetic.terms.static_vlasov import build_static_vlasov_rhs
from genejax_refactor.model import StageContext
from genejax_refactor.runtime import RuntimeReport, RuntimeRunResult
from genejax_refactor.runtime.materialization import (
    gather_state_from_axis,
    gather_state_from_phi,
    local_phi_rank_layouts,
    local_rank_layouts,
    process_local_context,
    process_local_stage_diagnostics,
    split_state_by_axis,
    split_state_by_phi,
)
from genejax_refactor.state import DynamicState, FieldState
from genejax_refactor.timestep.stage_inputs import build_kinetic_field_stage_inputs
from genejax_refactor.validation import build_alignment_status
from genejax_refactor.workflows import (
    RunRequest,
    allocate_initial_state_from_request,
    build_static_model_from_request,
    build_step_context,
    run_case,
    solve_fields_for_state,
)
from genejax_refactor.workflows.output import (
    _append_em_fields,
    _append_time_only,
    write_initial_outputs,
    write_run_outputs,
)

ORACLE_TOLERANCE = 1.0e-10


def test_run_request_defaults_match_genejax_run_path() -> None:
    params = Path(__file__).resolve().parents[2] / "data" / "audit_ref" / "default" / "params_in.txt"

    request = RunRequest.from_paths(params)

    assert request.paths.mesh == params.parent / "mesh.nc"
    assert request.paths.equilibrium == params.parent / "TCV-X21.nc"
    assert request.paths.output_dir == params.parent / "genejax_refactor_run"
    assert request.field_solver == "gmg"
    assert request.n_timesteps == 1
    assert request.iterative_tol == 1.0e-8
    assert request.gmg_preconditioner_precision == "fp32"
    assert request.field_recycle_rank is None
    assert request.quasineutrality_recycle_rank == 0
    assert request.ampere_recycle_rank == 0
    assert request.ohm_recycle_rank == 0
    assert request.field_solve_distribution == "owner_broadcast"
    assert request.output_distribution == "auto"
    assert request.sharding == "single"
    assert request.distributed_backend == "local"
    assert request.jax_mode == "single_host"
    assert request.time_scheme == "rk4"
    static_model = build_static_model_from_request(request)
    assert static_model.policies["field"]["policy"].atol == 1.0e-20
    assert static_model.policies["field"]["recycle_predictor"].quasineutrality_rank == 0
    assert static_model.policies["field"]["recycle_predictor"].ampere_rank == 0
    assert static_model.policies["field"]["recycle_predictor"].ohm_rank == 0
    assert static_model.kinetic_static_arrays["collision"].get("production_collision_rhs")
    assert static_model.plans["collision"].include_relaxation is False


def test_phi_sharding_accepts_default_gmg_solver(tmp_path: Path) -> None:
    params = _write_case(tmp_path)

    request = RunRequest.from_paths(params, sharding="phi")

    assert request.field_solver == "gmg"


def test_build_step_context_preserves_sharding_parts_metadata(tmp_path: Path) -> None:
    params = _write_case(tmp_path, n_phi=4, n_vp=8, n_mu=2)
    request = RunRequest.from_paths(params, field_solver="direct", sharding="phi")
    static_model = build_static_model_from_request(request)
    initial_state = solve_fields_for_state(
        static_model,
        allocate_initial_state_from_request(request, static_model),
    )

    context = build_step_context(
        request,
        static_model=static_model,
        initial_state=initial_state,
    )

    assert dict(context.plan.metadata)["sharding_parts"] == 2


def test_run_request_solver_knobs_map_to_gmg_policy() -> None:
    params = Path(__file__).resolve().parents[2] / "data" / "audit_ref" / "default" / "params_in.txt"

    request = RunRequest.from_paths(
        params,
        field_solver="multigrid",
        iterative_tol=2.0e-9,
        iterative_atol=3.0e-13,
        iterative_maxiter=17,
        gmg_preconditioner_precision="fp64",
        quasineutrality_recycle_rank=0,
        ampere_recycle_rank=8,
        ohm_recycle_rank=3,
        field_solve_distribution="equation_split",
    )
    static_model = build_static_model_from_request(request)
    policy = static_model.policies["field"]["policy"]

    assert request.field_solver == "gmg"
    assert policy.tol == 2.0e-9
    assert policy.atol == 3.0e-13
    assert policy.maxiter == 17
    assert policy.preconditioner_precision == "fp64"
    assert static_model.policies["field"]["gmg_preconditioner_precision"] == "fp64"
    assert static_model.policies["field"]["recycle_predictor"].quasineutrality_rank == 0
    assert static_model.policies["field"]["recycle_predictor"].ampere_rank == 8
    assert static_model.policies["field"]["recycle_predictor"].ohm_rank == 3
    assert static_model.policies["field"]["field_solve_distribution"] == "equation_split"


def test_field_recycle_rank_alias_sets_qn_and_ampere(tmp_path: Path) -> None:
    params = _write_case(tmp_path)

    request = RunRequest.from_paths(params, field_recycle_rank=2)
    static_model = build_static_model_from_request(request)

    assert request.quasineutrality_recycle_rank == 2
    assert request.ampere_recycle_rank == 2
    assert static_model.policies["field"]["recycle_predictor"].quasineutrality_rank == 2
    assert static_model.policies["field"]["recycle_predictor"].ampere_rank == 2


def test_run_request_rejects_negative_recycle_rank(tmp_path: Path) -> None:
    params = _write_case(tmp_path)

    with pytest.raises(ValueError, match="field_recycle_rank"):
        RunRequest.from_paths(params, field_recycle_rank=-1)
    with pytest.raises(ValueError, match="quasineutrality_recycle_rank"):
        RunRequest.from_paths(params, quasineutrality_recycle_rank=-1)
    with pytest.raises(ValueError, match="ampere_recycle_rank"):
        RunRequest.from_paths(params, ampere_recycle_rank=-1)
    with pytest.raises(ValueError, match="ohm_recycle_rank"):
        RunRequest.from_paths(params, ohm_recycle_rank=-1)


def test_run_request_accepts_source_reduce_field_distribution() -> None:
    params = Path(__file__).resolve().parents[2] / "data" / "audit_ref" / "default" / "params_in.txt"

    request = RunRequest.from_paths(params, field_solve_distribution="source_reduce")

    assert request.field_solve_distribution == "source_reduce"


def test_run_request_accepts_ab4_time_scheme() -> None:
    params = Path(__file__).resolve().parents[2] / "data" / "audit_ref" / "default" / "params_in.txt"

    request = RunRequest.from_paths(params, time_scheme="adams-bashforth-4")

    assert request.time_scheme == "ab4"


def test_run_request_accepts_three_eighths_rk4_for_direct_solver() -> None:
    params = Path(__file__).resolve().parents[2] / "data" / "audit_ref" / "default" / "params_in.txt"

    request = RunRequest.from_paths(params, field_solver="direct", time_scheme="rk4-3/8")

    assert request.time_scheme == "rk4-3/8"


def test_run_request_accepts_three_eighths_rk4_for_gmg_solver(tmp_path: Path) -> None:
    params = _write_case(tmp_path)

    request = RunRequest.from_paths(params, field_solver="gmg", time_scheme="rk4-3/8")

    assert request.field_solver == "gmg"
    assert request.time_scheme == "rk4-3/8"


def test_ab4_rejects_axis_sharding(tmp_path: Path) -> None:
    params = _write_case(tmp_path)

    with pytest.raises(NotImplementedError, match="ab4"):
        RunRequest.from_paths(params, time_scheme="ab4", sharding="phi")


def test_process_local_source_reduce_diagnostics_disallow_full_distribution_gather() -> None:
    diagnostics = process_local_stage_diagnostics(
        process_count=2,
        field_solve_distribution="source_reduce",
    )
    metadata = dict(diagnostics.metadata())

    assert metadata["field_source_reduce_count"] == 1
    assert metadata["field_broadcast_count"] == 0
    assert metadata["local_rhs_term_count"] == 1
    assert metadata["unsupported_global_term_count"] == 0
    assert metadata["full_distribution_gather_count"] == 0


def test_run_request_rejects_unimplemented_distributed_solver(tmp_path: Path) -> None:
    params = _write_case(tmp_path)

    with pytest.raises(NotImplementedError, match="distributed field solver"):
        RunRequest.from_paths(params, field_solve_distribution="distributed_solver")


def test_run_request_rejects_distributed_jax_mode_without_jax_backend(tmp_path: Path) -> None:
    params = _write_case(tmp_path)

    with pytest.raises(ValueError, match="requires distributed_backend='jax'"):
        RunRequest.from_paths(params, field_solver="direct", sharding="phi", jax_mode="distributed")


def test_jax_distributed_guardrails_reject_unsafe_modes(tmp_path: Path) -> None:
    params = _write_case(tmp_path)

    for axis in ("phi", "vp", "mu", "sp"):
        request = RunRequest.from_paths(
            params,
            field_solver="direct",
            field_solve_distribution="source_reduce",
            sharding=axis,
            distributed_backend="jax",
            jax_mode="distributed",
        )
        assert request.sharding in {"phi", "v_parallel", "mu", "species"}

    with pytest.raises(ValueError, match="source_reduce"):
        RunRequest.from_paths(
            params,
            field_solver="direct",
            field_solve_distribution="owner_broadcast",
            sharding="phi",
            distributed_backend="jax",
            jax_mode="distributed",
        )
    with pytest.raises(ValueError, match="global distribution output"):
        RunRequest.from_paths(
            params,
            field_solver="direct",
            field_solve_distribution="source_reduce",
            sharding="phi",
            distributed_backend="jax",
            jax_mode="distributed",
            output_distribution="global",
        )


def test_gmg_policy_zeros_bpar_when_bpar_is_disabled() -> None:
    params = Path(__file__).resolve().parents[2] / "data" / "audit_ref" / "default" / "params_in.txt"

    request = RunRequest.from_paths(params, field_solver="gmg")
    static_model = build_static_model_from_request(request)

    assert request.run.gyrokinetic_system.with_bpar is False
    assert static_model.policies["field"]["policy"].bpar_mode == "zero"


def test_tcv_gmg_hierarchy_matches_current_genejax() -> None:
    from genejax.jax.initialization import build_initial_distribution
    from genejax.jax.operators import field_inputs as current_field_inputs
    from genejax.jax.stage import field_operator_hierarchies_for_stage
    from genejax.workflows.context import build_static_context_from_ref
    from genejax.workflows.jax_runtime import build_jax_static_context

    root = Path(__file__).resolve().parents[2]
    case_root = root / "case" / "genex_tcv_gmg_3layer"
    params = case_root / "params_in.txt"
    mesh = case_root / "mesh.nc"
    equilibrium = case_root / "TCV-X21.nc"

    current_host = build_static_context_from_ref(params_path=params, mesh_path=mesh, equilibrium_path=equilibrium)
    current_static = build_jax_static_context(current_host, n_phi=8)
    current_inputs = current_field_inputs(build_initial_distribution(current_static), current_static)
    current = field_operator_hierarchies_for_stage(current_inputs, current_static, 0)

    request = RunRequest.from_paths(params, mesh=mesh, equilibrium=equilibrium, field_solver="gmg")
    static_model = build_static_model_from_request(request)
    state = allocate_initial_state_from_request(request, static_model)
    refactor_inputs = build_maxwell_field_inputs(state.distribution, static_model.field_inputs_static)
    refactor_qn = assemble_quasineutrality_request(
        refactor_inputs.co_qn[0],
        refactor_inputs.b_qn[0],
        static_model.field_static,
        static_model.field_caches,
    )
    refactor_ampere = assemble_ampere_request(
        refactor_inputs.b_amps_law[0],
        static_model.field_static,
        static_model.field_caches,
    )

    for refactor_request, current_levels in (
        (refactor_qn, current[3]),
        (refactor_ampere, current[7]),
    ):
        for refactor_level, current_level in zip(refactor_request.level_operators, current_levels, strict=True):
            assert _relative_l2(refactor_level["coeffs"], current_level["coeffs"]) <= ORACLE_TOLERANCE
            assert _relative_l2(refactor_level["diag"], current_level["diag"]) <= ORACLE_TOLERANCE


def test_tcv_direct_static_model_builder_fills_runtime_slots() -> None:
    params = Path(__file__).resolve().parents[2] / "data" / "audit_ref" / "default" / "params_in.txt"
    request = RunRequest.from_paths(params)

    static_model = build_static_model_from_request(request)

    assert static_model.mesh["n_phi"] == 8
    assert static_model.mesh["n_mesh"] == 5194
    assert static_model.velocity_grid.vp.shape == (20,)
    assert static_model.field_inputs_static["jacobian"].shape == (5194,)
    assert static_model.field_static.field_solver_arrays["gmg_n_levels"] == 3
    assert static_model.plans["static_vlasov"].include_vp_advection is True
    assert static_model.policies["field"]["solver"] == "gmg"


def test_initial_state_uses_real_numeric_arrays(tmp_path: Path) -> None:
    params = _write_case(tmp_path, n_timesteps=0)
    request = RunRequest.from_paths(params, output_dir=tmp_path / "out", field_solver="direct")
    static_model = build_static_model_from_request(request)

    state = allocate_initial_state_from_request(request, static_model)

    assert state.distribution.shape == (4, 2, 9, 8, 3)
    assert state.fields.phi.shape == (4, 9)
    assert np.all(np.isfinite(state.distribution))
    assert state.sharding_layout.local_shape(("phi", "mesh")) == (4, 9)


def test_canonical_initial_state_uses_real_numeric_arrays(tmp_path: Path) -> None:
    canonical_params = _write_case(tmp_path / "canonical", n_timesteps=0, use_canonical_maxw=True)
    canonical_request = RunRequest.from_paths(
        canonical_params,
        output_dir=tmp_path / "canonical_out",
        field_solver="direct",
    )
    canonical_static = build_static_model_from_request(canonical_request)

    canonical_state = allocate_initial_state_from_request(canonical_request, canonical_static)

    noncanonical_params = _write_case(tmp_path / "noncanonical", n_timesteps=0)
    noncanonical_request = RunRequest.from_paths(
        noncanonical_params,
        output_dir=tmp_path / "noncanonical_out",
        field_solver="direct",
    )
    noncanonical_static = build_static_model_from_request(noncanonical_request)
    noncanonical_state = allocate_initial_state_from_request(noncanonical_request, noncanonical_static)

    assert canonical_state.distribution.shape == (4, 2, 9, 8, 3)
    assert np.all(np.isfinite(canonical_state.distribution))
    assert not np.allclose(canonical_state.distribution, noncanonical_state.distribution)


@pytest.mark.parametrize(
    ("axis", "process_index", "process_count", "expected_shape", "expected_slice", "field_shape"),
    [
        ("phi", 15, 16, (2, 2, 9, 80, 20), (30, 32), (2, 9)),
        ("species", 1, 2, (32, 1, 9, 80, 20), (1, 2), (32, 9)),
        ("v_parallel", 15, 16, (32, 2, 9, 5, 20), (75, 80), (32, 9)),
        ("mu", 9, 10, (32, 2, 9, 80, 2), (18, 20), (32, 9)),
    ],
)
def test_process_local_initial_state_allocates_only_local_axis_slice(
    tmp_path: Path,
    axis: str,
    process_index: int,
    process_count: int,
    expected_shape: tuple[int, ...],
    expected_slice: tuple[int, int],
    field_shape: tuple[int, int],
) -> None:
    params = _write_case(tmp_path, n_timesteps=0, n_phi=32, n_vp=80, n_mu=20)
    request = RunRequest.from_paths(params, output_dir=tmp_path / "out", field_solver="direct", sharding=axis)
    static_model = build_static_model_from_request(request)
    context = process_local_context(
        {
            "phi": 32,
            "species": 2,
            "mesh": 9,
            "v_parallel": 80,
            "mu": 20,
        },
        axis=request.sharding,
        process_index=process_index,
        process_count=process_count,
        primary_writer=False,
    )

    state = allocate_initial_state_from_request(request, static_model, process_context=context)

    assert state.distribution.shape == expected_shape
    assert state.fields.phi.shape == field_shape
    assert context.process_local_slice == expected_slice
    assert dict(state.sharding_layout.metadata)["storage"] == "process_local"


def test_owned_vp_terms_hyperviscosity_flag_is_static() -> None:
    import jax.numpy as jnp

    from genejax_refactor.timestep.process_local_runner import _owned_vp_terms_from_halo

    halo = jnp.asarray(np.arange(8, dtype=np.float64) ** 4).reshape((1, 1, 1, 8, 1))
    distribution = halo[..., 2:6, :]
    prefac_cd_vp = jnp.asarray(2.0, dtype=jnp.float64)
    prefac_hyp_vp = jnp.asarray(3.0, dtype=jnp.float64)

    dfdvp, hyp_disabled = _owned_vp_terms_from_halo(
        halo,
        distribution,
        prefac_cd_vp,
        prefac_hyp_vp,
        with_hyp_vp=False,
    )
    _, hyp_enabled = _owned_vp_terms_from_halo(
        halo,
        distribution,
        prefac_cd_vp,
        prefac_hyp_vp,
        with_hyp_vp=True,
    )

    width = 2
    local_v = distribution.shape[3]
    center = np.asarray(halo[..., width : width + local_v, :])
    right1 = np.asarray(halo[..., width + 1 : width + 1 + local_v, :])
    right2 = np.asarray(halo[..., width + 2 : width + 2 + local_v, :])
    left1 = np.asarray(halo[..., width - 1 : width - 1 + local_v, :])
    left2 = np.asarray(halo[..., width - 2 : width - 2 + local_v, :])
    expected_dfdvp = 2.0 * (-right2 / 12.0 + 2.0 * right1 / 3.0 - 2.0 * left1 / 3.0 + left2 / 12.0)
    expected_hyp = -3.0 * (left2 - 4.0 * left1 + 6.0 * center - 4.0 * right1 + right2)

    np.testing.assert_allclose(dfdvp, expected_dfdvp)
    np.testing.assert_allclose(hyp_disabled, np.zeros_like(distribution))
    np.testing.assert_allclose(hyp_enabled, expected_hyp)


def test_cached_collision_logarithm_uses_process_local_velocity_arrays(monkeypatch) -> None:
    jnp = pytest.importorskip("jax.numpy")
    from genejax_refactor.workflows import execution as execution_module

    captured = {}

    def fake_collision_coulomb_logarithm(distribution, arrays, params):
        captured["distribution_shape"] = tuple(distribution.shape)
        captured["vp_shape"] = tuple(arrays["vp"].shape)
        captured["mu_shape"] = tuple(arrays["mu"].shape)
        captured["params"] = params
        return jnp.ones(distribution.shape[:3], dtype=jnp.float64)

    static_model = SimpleNamespace(
        kinetic_static_arrays={
            "collision": {
                "production_collision_rhs": True,
                "collision_arrays": {
                    "vp": jnp.arange(8, dtype=jnp.float64),
                    "mu": jnp.arange(4, dtype=jnp.float64),
                },
                "collision_params": {"sentinel": True},
            }
        }
    )
    context = process_local_context(
        {
            "phi": 4,
            "species": 2,
            "mesh": 9,
            "v_parallel": 8,
            "mu": 4,
        },
        axis="v_parallel",
        process_index=0,
        process_count=4,
        primary_writer=True,
    )
    state = SimpleNamespace(distribution=jnp.zeros((4, 2, 9, 2, 4), dtype=jnp.float64))

    monkeypatch.setattr(execution_module, "collision_coulomb_logarithm", fake_collision_coulomb_logarithm)
    collog = execution_module._cached_collision_logarithm(static_model, state, process_context=context)

    assert collog is not None
    assert collog.shape == state.distribution.shape[:3]
    assert captured["distribution_shape"] == (4, 2, 9, 2, 4)
    assert captured["vp_shape"] == (2,)
    assert captured["mu_shape"] == (4,)
    assert captured["params"] == {"sentinel": True}


@pytest.mark.parametrize(
    ("axis", "process_count"),
    [("phi", 4), ("species", 2), ("v_parallel", 4), ("mu", 2)],
)
def test_process_local_initial_noise_uses_global_axis_indices(
    tmp_path: Path,
    axis: str,
    process_count: int,
) -> None:
    params = _write_case(tmp_path, n_timesteps=0, n_phi=8, n_mu=4, deterministic_noise=True)
    with Dataset(params.parent / "mesh.nc", "a") as ds:
        ds["parcon"]["not_in_target"][:] = np.ones((8, 9), dtype=np.float64)
    request = RunRequest.from_paths(params, output_dir=tmp_path / "out", field_solver="direct", sharding=axis)
    static_model = build_static_model_from_request(request)
    global_state = allocate_initial_state_from_request(request, static_model)

    for process_index in range(process_count):
        context = process_local_context(
            {
                "phi": 8,
                "species": 2,
                "mesh": 9,
                "v_parallel": 8,
                "mu": 4,
            },
            axis=request.sharding,
            process_index=process_index,
            process_count=process_count,
            primary_writer=process_index == 0,
        )
        local_state = allocate_initial_state_from_request(request, static_model, process_context=context)
        start, end = context.process_local_slice
        np.testing.assert_allclose(
            local_state.distribution,
            _slice_distribution_axis(global_state.distribution, request.sharding, start, end),
        )


def test_tcv_direct_initial_distribution_matches_genex_checkpoint() -> None:
    root = Path(__file__).resolve().parents[2]
    case_root = root / "case" / "genex_tcv_direct_1level"
    params = case_root / "params_in.txt"
    request = RunRequest.from_paths(
        params,
        mesh=case_root / "mesh.nc",
        equilibrium=case_root / "TCV-X21.nc",
    )
    static_model = build_static_model_from_request(request)

    state = allocate_initial_state_from_request(request, static_model)
    expected = _load_checkpoint_distribution(case_root / "part_1" / "checkpoint_1.nc")

    assert _relative_l2(state.distribution, expected) <= ORACLE_TOLERANCE


def test_tcv_direct_kinetic_rhs_matches_current_genejax_oracle() -> None:
    import jax.numpy as jnp
    from genejax.jax.initialization import build_initial_distribution
    from genejax.jax.operators import collision_rhs, static_rhs
    from genejax.workflows.context import build_static_context_from_ref
    from genejax.workflows.jax_runtime import build_jax_static_context

    root = Path(__file__).resolve().parents[2]
    params = root / "data" / "audit_ref" / "default" / "params_in.txt"
    mesh = root / "data" / "audit_ref" / "default" / "mesh.nc"
    equilibrium = root / "data" / "audit_ref" / "default" / "TCV-X21.nc"
    current_host = build_static_context_from_ref(params_path=params, mesh_path=mesh, equilibrium_path=equilibrium)
    current_static = build_jax_static_context(current_host, n_phi=8)
    current_f = build_initial_distribution(current_static)
    zero_field = jnp.zeros((8, 5194), dtype=jnp.float64)
    current_static_rhs = static_rhs(current_f, zero_field, zero_field, zero_field, current_static)
    current_collision_rhs = collision_rhs(current_f, None, current_static)

    request = RunRequest.from_paths(params, mesh=mesh, equilibrium=equilibrium)
    static_model = build_static_model_from_request(request)
    state = allocate_initial_state_from_request(request, static_model)
    inputs = build_kinetic_field_stage_inputs(
        StageContext(static_model=static_model, state=state, stage_time=0.0, stage_index=1)
    )
    refactor_static_rhs = build_static_vlasov_rhs(
        inputs.static_inputs,
        plan=static_model.plans["static_vlasov"],
    ).rhs
    refactor_collision_rhs = build_collision_rhs(
        inputs.collision_inputs,
        plan=static_model.plans["collision"],
    ).rhs

    assert _relative_l2(refactor_static_rhs, current_static_rhs) <= ORACLE_TOLERANCE
    assert _relative_l2(refactor_collision_rhs, current_collision_rhs) <= ORACLE_TOLERANCE
    assert _relative_l2(
        refactor_static_rhs + refactor_collision_rhs,
        current_static_rhs + current_collision_rhs,
    ) <= ORACLE_TOLERANCE


def test_tcv_direct_dynamic_ohm_induction_matches_current_genejax_oracle() -> None:
    import jax.numpy as jnp
    from genejax.jax.initialization import build_initial_distribution
    from genejax.jax.integrator import _solve_ohms, make_solver_state
    from genejax.jax.operators import collision_rhs, dynamic_rhs, ohms_inputs, static_rhs
    from genejax.jax.types import JaxState
    from genejax.workflows.context import build_static_context_from_ref
    from genejax.workflows.jax_runtime import build_jax_static_context

    root = Path(__file__).resolve().parents[2]
    params = root / "data" / "audit_ref" / "default" / "params_in.txt"
    mesh = root / "data" / "audit_ref" / "default" / "mesh.nc"
    equilibrium = root / "data" / "audit_ref" / "default" / "TCV-X21.nc"
    current_host = build_static_context_from_ref(params_path=params, mesh_path=mesh, equilibrium_path=equilibrium)
    current_static = build_jax_static_context(current_host, n_phi=8)
    current_f = build_initial_distribution(current_static)
    zero_field = jnp.zeros((8, 5194), dtype=jnp.float64)
    current_state = JaxState(
        time=jnp.asarray(0.0),
        step_index=jnp.asarray(0),
        phi=zero_field,
        apar=zero_field,
        bpar=zero_field,
        f=current_f,
    )
    current_pre_dynamic = (
        static_rhs(current_f, zero_field, zero_field, zero_field, current_static)
        + collision_rhs(current_f, None, current_static)
    )
    current_lambda_ohm, current_b_ohm = ohms_inputs(current_f, current_pre_dynamic, current_static)
    current_epar, _diagnostics = _solve_ohms(
        current_state,
        current_static,
        current_lambda_ohm,
        current_b_ohm,
        make_solver_state(ohms_law_backend="direct"),
        initial_guess=zero_field,
    )
    current_dynamic = dynamic_rhs(current_f, current_epar, current_static)

    request = RunRequest.from_paths(params, mesh=mesh, equilibrium=equilibrium)
    static_model = build_static_model_from_request(request)
    state = allocate_initial_state_from_request(request, static_model)
    inputs = build_kinetic_field_stage_inputs(
        StageContext(static_model=static_model, state=state, stage_time=0.0, stage_index=1)
    )
    refactor_static_rhs = build_static_vlasov_rhs(
        inputs.static_inputs,
        plan=static_model.plans["static_vlasov"],
    ).rhs
    refactor_collision_rhs = build_collision_rhs(
        inputs.collision_inputs,
        plan=static_model.plans["collision"],
    ).rhs
    pre_dynamic = _PreDynamic(refactor_static_rhs + refactor_collision_rhs)
    refactor_ohm = build_ohm_inputs_from_kinetic_pre_dynamic(
        state.distribution,
        pre_dynamic,
        static_model.ohm_arrays,
    )
    fields = solve_field_stage_direct(
        build_maxwell_field_inputs(state.distribution, static_model.field_inputs_static),
        static_model.field_static,
        static_model.field_caches,
        ohm_inputs=refactor_ohm,
    )
    induction_inputs = replace(
        inputs.induction_inputs,
        fields={**inputs.induction_inputs.fields, "epar": fields.epar},
    )
    refactor_dynamic = build_induction_rhs(induction_inputs, plan=static_model.plans["induction"]).rhs

    assert _relative_l2(refactor_ohm.lambda_ohm, current_lambda_ohm) <= ORACLE_TOLERANCE
    assert _relative_l2(refactor_ohm.b_ohm, current_b_ohm) <= ORACLE_TOLERANCE
    assert _relative_l2(fields.epar, current_epar) <= ORACLE_TOLERANCE
    assert _relative_l2(refactor_dynamic, current_dynamic) <= ORACLE_TOLERANCE


def test_run_case_emits_events_report_and_outputs(tmp_path: Path) -> None:
    params = _write_case(tmp_path, n_timesteps=1)
    request = RunRequest.from_paths(params, output_dir=tmp_path / "out", field_solver="direct")

    artifacts = run_case(request)

    assert artifacts.report.final_step == 1
    assert artifacts.report.step_count == 1
    assert (tmp_path / "out" / "events.json").exists()
    assert (tmp_path / "out" / "genejax_refactor_run_summary.json").exists()
    assert (tmp_path / "out" / "part_1" / "checkpoint_1.nc").exists()
    assert (tmp_path / "out" / "part_1" / "diagnostics.json").exists()
    assert (tmp_path / "out" / "part_1" / "em_fields.nc").exists()
    assert (tmp_path / "out" / "part_1" / "mom_0d.nc").exists()
    assert (tmp_path / "out" / "part_1" / "mom_2d.nc").exists()
    assert (tmp_path / "out" / "part_2" / "checkpoint_1.nc").exists()
    assert (tmp_path / "out" / "part_2" / "diagnostics.json").exists()
    assert (tmp_path / "out" / "part_2" / "em_fields.nc").exists()
    diagnostics = json.loads((tmp_path / "out" / "part_2" / "diagnostics.json").read_text(encoding="utf-8"))
    assert diagnostics["field_tol_estimate"]["stage_count"] == 4
    assert diagnostics["field_tol_estimate"]["stages"][0]["reason"] == "first_stage_no_previous_rhs"
    assert "min_estimated_field_tol" in diagnostics["field_tol_estimate"]
    history = (tmp_path / "out" / "part_2" / "diagnostics_history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(history) == 1
    assert np.all(np.isfinite(artifacts.run_result.state.distribution))
    assert dict(artifacts.report.metadata)["audit_tolerance"] == ORACLE_TOLERANCE
    _assert_genejax_style_checkpoint(
        tmp_path / "out" / "part_1" / "checkpoint_1.nc",
        expected_state=_initial_state_for_request(request),
    )
    _assert_genejax_style_em_fields(
        tmp_path / "out" / "part_1" / "em_fields.nc",
        expected_states=(_initial_state_for_request(request),),
    )
    _assert_genejax_style_checkpoint(
        tmp_path / "out" / "part_2" / "checkpoint_1.nc",
        expected_state=artifacts.run_result.state,
    )
    _assert_genejax_style_em_fields(
        tmp_path / "out" / "part_2" / "em_fields.nc",
        expected_states=(artifacts.run_result.state,),
    )
    assert any(item["kind"] == "summary" for item in artifacts.output_manifest)


def test_restart_from_checkpoint_continues_single_process_run(tmp_path: Path) -> None:
    params = _write_case(tmp_path, n_timesteps=1)
    first = run_case(RunRequest.from_paths(params, output_dir=tmp_path / "first", field_solver="direct"))

    restart_params = _write_case(tmp_path, n_timesteps=1, start_from_checkpoint=True)
    restarted = run_case(
        RunRequest.from_paths(
            restart_params,
            output_dir=tmp_path / "restart",
            field_solver="direct",
            restart_dir=first.output_dir,
        )
    )
    reference_params = _write_case(tmp_path, n_timesteps=2)
    reference = run_case(
        RunRequest.from_paths(reference_params, output_dir=tmp_path / "reference", field_solver="direct")
    )

    assert restarted.run_result.state.step == 2
    assert _relative_l2(restarted.run_result.state.distribution, reference.run_result.state.distribution) <= ORACLE_TOLERANCE
    assert _relative_l2(restarted.run_result.state.fields.phi, reference.run_result.state.fields.phi) <= ORACLE_TOLERANCE
    assert _relative_l2(restarted.run_result.state.fields.apar, reference.run_result.state.fields.apar) <= ORACLE_TOLERANCE


def test_phi_sharded_restart_continues_from_global_checkpoint(tmp_path: Path) -> None:
    params = _write_case(tmp_path, n_timesteps=1)
    first = run_case(
        RunRequest.from_paths(params, output_dir=tmp_path / "first", field_solver="direct", sharding="phi")
    )

    restart_params = _write_case(tmp_path, n_timesteps=1, start_from_checkpoint=True)
    restarted = run_case(
        RunRequest.from_paths(
            restart_params,
            output_dir=tmp_path / "restart",
            field_solver="direct",
            sharding="phi",
            restart_dir=first.output_dir,
        )
    )
    reference_params = _write_case(tmp_path, n_timesteps=2)
    reference = run_case(
        RunRequest.from_paths(reference_params, output_dir=tmp_path / "reference", field_solver="direct")
    )

    assert restarted.run_result.state.step == 2
    assert dict(restarted.run_result.state.sharding_layout.metadata)["storage"] == "global_primary_materialized"
    assert _relative_l2(restarted.run_result.state.distribution, reference.run_result.state.distribution) <= ORACLE_TOLERANCE
    assert _relative_l2(restarted.run_result.state.fields.phi, reference.run_result.state.fields.phi) <= ORACLE_TOLERANCE
    assert _relative_l2(restarted.run_result.state.fields.apar, reference.run_result.state.fields.apar) <= ORACLE_TOLERANCE


def test_alignment_status_report_lists_genex_surfaces() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    report = build_alignment_status(repo_root)
    completion_plan = repo_root / "refactor" / "docs" / "overview" / "refactor_v1_completion_plan.md"
    readme = repo_root / "refactor" / "README.md"
    docs_index = repo_root / "refactor" / "docs" / "index.md"

    assert report["schema"] == "genejax_refactor.alignment_status.v1"
    assert report["oracle"] == "GENEX direct output + refactor GMG MMS"
    assert completion_plan.exists()
    assert "Refactor v1 Completion Plan" in completion_plan.read_text(encoding="utf-8")
    assert "docs/overview/refactor_v1_completion_plan.md" in readme.read_text(encoding="utf-8")
    assert "overview/refactor_v1_completion_plan" in docs_index.read_text(encoding="utf-8")
    case_names = {item["name"] for item in report["cases"]}
    assert "genex_tcv_direct_1level" in case_names
    assert "gmg_annulus_mms" in case_names
    assert "genex_tcv_gmg_3level" not in case_names
    cases = {item["name"]: item for item in report["cases"]}
    assert cases["genex_tcv_direct_1level"]["audit_role"] == "production_direct"
    assert cases["gmg_annulus_mms"]["audit_role"] == "solver_quality"
    assert report["surfaces"]["refactor_v1"] == "complete"
    assert report["surfaces"]["output_cadence"] == "implemented"
    assert report["surfaces"]["single_process_direct"] == "production_audit"
    assert report["surfaces"]["single_process_gmg"] == "implemented_mms_audited"
    assert report["surfaces"]["sharded_runtime"] == "phi_local_parity_audited"
    assert report["surfaces"]["sharded_gmg"] == "distribution_axis_default_audited"
    assert report["surfaces"]["sharded_restart"] == "phi_local_restart_audited"
    assert report["surfaces"]["jax_sharding_phi"] == "audited"
    assert report["surfaces"]["jax_sharding_v_parallel"] == "audited"
    assert report["surfaces"]["jax_sharding_mu"] == "audited"
    assert report["surfaces"]["jax_sharding_species"] == "audited"
    assert report["surfaces"]["jax_sharding_mesh"] == "planned_field_solver_domain_decomposition"
    assert report["surfaces"]["jax_distributed"] == "process_local_source_reduce_audited"
    assert report["surfaces"]["field_source_reduce"] == "direct_runtime_audited"
    assert report["surfaces"]["distributed_field_solver"] == "planned"


def test_run_request_rejects_non_rk4(tmp_path: Path) -> None:
    params = _write_case(tmp_path, scheme="euler")

    with pytest.raises(ValueError, match="rk4"):
        RunRequest.from_paths(params)


def test_phi_sharded_run_case_smoke_matches_single_process(tmp_path: Path) -> None:
    params = _write_case(tmp_path, n_timesteps=1)
    single = run_case(
        RunRequest.from_paths(
            params,
            output_dir=tmp_path / "single",
            field_solver="direct",
            sharding="single",
        )
    )
    sharded = run_case(
        RunRequest.from_paths(
            params,
            output_dir=tmp_path / "phi",
            field_solver="direct",
            sharding="phi",
        )
    )

    assert sharded.run_result.state.sharding_layout.process_count == 2
    metadata = dict(sharded.run_result.state.sharding_layout.metadata)
    assert metadata["mode"] == "phi"
    assert metadata["storage"] == "global_primary_materialized"
    assert metadata["materialization"] == "gather_to_primary"
    assert _relative_l2(sharded.run_result.state.distribution, single.run_result.state.distribution) <= ORACLE_TOLERANCE
    assert _relative_l2(sharded.run_result.state.fields.phi, single.run_result.state.fields.phi) <= ORACLE_TOLERANCE
    assert _relative_l2(sharded.run_result.state.fields.apar, single.run_result.state.fields.apar) <= ORACLE_TOLERANCE
    assert (tmp_path / "phi" / "genejax_refactor_run_summary.json").exists()
    with (tmp_path / "phi" / "genejax_refactor_run_summary.json").open(encoding="utf-8") as handle:
        summary = json.load(handle)
    assert dict(summary["metadata"])["sharding_materialization"] == "gather_to_primary"


def test_phi_sharded_run_case_defaults_to_gmg_solver(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    case_root = root / "case" / "genex_tcv_gmg_3layer"
    params = _write_one_step_gmg_case(tmp_path, case_root=case_root)
    artifacts = run_case(
        RunRequest.from_paths(
            params,
            mesh=case_root / "mesh.nc",
            equilibrium=case_root / "TCV-X21.nc",
            output_dir=tmp_path / "phi_gmg",
            sharding="phi",
        )
    )
    metadata = dict(artifacts.report.metadata)

    assert metadata["field_solver"] == "gmg"
    assert metadata["runtime"] == "phi"
    assert np.all(np.isfinite(np.asarray(artifacts.run_result.state.distribution)))
    assert np.all(np.isfinite(np.asarray(artifacts.run_result.state.fields.phi)))
    assert (tmp_path / "phi_gmg" / "genejax_refactor_run_summary.json").exists()


@pytest.mark.parametrize(
    ("axis", "n_phi"),
    [
        ("phi", 4),
        ("phi", 5),
        ("v_parallel", 4),
        ("mu", 4),
        ("species", 4),
    ],
)
def test_axis_split_gather_roundtrip_preserves_global_state(
    tmp_path: Path,
    axis: str,
    n_phi: int,
) -> None:
    params = _write_case(tmp_path, n_phi=n_phi)
    request = RunRequest.from_paths(params, field_solver="direct", sharding=axis)
    static_model = build_static_model_from_request(request)
    state = allocate_initial_state_from_request(request, static_model)
    axis_sizes = {
        "phi": n_phi,
        "species": len(request.run.species),
        "mesh": int(static_model.mesh["n_mesh"]),
        "v_parallel": int(static_model.velocity_grid.vp.size),
        "mu": int(static_model.velocity_grid.mu.size),
    }
    rank_states = split_state_by_axis(state, local_rank_layouts(axis_sizes, axis=axis, parts=2), axis=axis)
    gathered = gather_state_from_axis(rank_states, axis=axis, fields=state.fields)

    np.testing.assert_array_equal(gathered.distribution, state.distribution)
    assert gathered.distribution.dtype == state.distribution.dtype
    assert gathered.sharding_layout.process_count == 2
    assert dict(gathered.sharding_layout.metadata)["primary_writer"] is True


def test_phi_split_gather_wrappers_remain_compatible(tmp_path: Path) -> None:
    params = _write_case(tmp_path, n_phi=5)
    request = RunRequest.from_paths(params, field_solver="direct", sharding="phi")
    static_model = build_static_model_from_request(request)
    state = allocate_initial_state_from_request(request, static_model)
    axis_sizes = {
        "phi": 5,
        "species": len(request.run.species),
        "mesh": int(static_model.mesh["n_mesh"]),
        "v_parallel": int(static_model.velocity_grid.vp.size),
        "mu": int(static_model.velocity_grid.mu.size),
    }
    rank_states = split_state_by_phi(state, local_phi_rank_layouts(axis_sizes, parts=2))
    gathered = gather_state_from_phi(rank_states, fields=state.fields)

    assert [rank_state.distribution.shape[0] for rank_state in rank_states] == [3, 2]
    np.testing.assert_array_equal(gathered.distribution, state.distribution)


@pytest.mark.parametrize("axis", ["v_parallel", "mu", "species"])
def test_other_axis_local_sharded_run_case_matches_single_process(tmp_path: Path, axis: str) -> None:
    params = _write_case(tmp_path, n_timesteps=1)
    single = run_case(
        RunRequest.from_paths(
            params,
            output_dir=tmp_path / "single",
            field_solver="direct",
            sharding="single",
        )
    )
    sharded = run_case(
        RunRequest.from_paths(
            params,
            output_dir=tmp_path / axis,
            field_solver="direct",
            sharding=axis,
        )
    )

    metadata = dict(sharded.run_result.state.sharding_layout.metadata)
    assert metadata["mode"] == axis
    assert _relative_l2(sharded.run_result.state.distribution, single.run_result.state.distribution) <= ORACLE_TOLERANCE
    assert _relative_l2(sharded.run_result.state.fields.phi, single.run_result.state.fields.phi) <= ORACLE_TOLERANCE
    assert _relative_l2(sharded.run_result.state.fields.apar, single.run_result.state.fields.apar) <= ORACLE_TOLERANCE


def test_jax_sharded_run_case_matches_single_process(tmp_path: Path) -> None:
    pytest.importorskip("jax")
    params = _write_case(tmp_path, n_timesteps=1)
    single = run_case(
        RunRequest.from_paths(
            params,
            output_dir=tmp_path / "single",
            field_solver="direct",
            sharding="single",
        )
    )
    sharded = run_case(
        RunRequest.from_paths(
            params,
            output_dir=tmp_path / "jax",
            field_solver="direct",
            sharding="phi",
            distributed_backend="jax",
        )
    )

    report_metadata = dict(sharded.report.metadata)
    assert report_metadata["distributed_backend"] == "jax"
    assert report_metadata["jax_mode"] == "single_host"
    assert report_metadata["jax_process_index"] == 0
    assert report_metadata["jax_process_count"] == 1
    assert report_metadata["primary_writer"] is True
    assert _relative_l2(sharded.run_result.state.distribution, single.run_result.state.distribution) <= ORACLE_TOLERANCE
    assert _relative_l2(sharded.run_result.state.fields.phi, single.run_result.state.fields.phi) <= ORACLE_TOLERANCE
    assert _relative_l2(sharded.run_result.state.fields.apar, single.run_result.state.fields.apar) <= ORACLE_TOLERANCE


@pytest.mark.parametrize("axis", ["phi", "v_parallel", "mu", "species"])
def test_jax_distributed_process_local_run_case_matches_single_process(tmp_path: Path, axis: str) -> None:
    pytest.importorskip("jax")
    params = _write_case(tmp_path, n_timesteps=1)
    single = run_case(
        RunRequest.from_paths(
            params,
            output_dir=tmp_path / "single",
            field_solver="direct",
            sharding="single",
        )
    )
    distributed = run_case(
        RunRequest.from_paths(
            params,
            output_dir=tmp_path / "distributed",
            field_solver="direct",
            field_solve_distribution="source_reduce",
            sharding=axis,
            distributed_backend="jax",
            jax_mode="distributed",
        )
    )

    report_metadata = dict(distributed.report.metadata)
    assert report_metadata["distributed_backend"] == "jax"
    assert report_metadata["jax_mode"] == "distributed"
    assert report_metadata["runtime_storage"] == "process_local"
    assert report_metadata["distribution_storage"] == "process_local"
    assert report_metadata["output_distribution"] == "sharded"
    assert report_metadata["global_distribution_gather_count"] == 0
    assert report_metadata["process_local_axis"] == axis
    assert report_metadata["process_local_process_index"] == 0
    assert report_metadata["primary_writer"] is True
    assert distributed.report.step_count == 1
    assert distributed.run_result.step_results == ()
    assert distributed.run_result.state.sharding_layout.process_count == 1
    assert dict(distributed.run_result.state.sharding_layout.metadata)["storage"] == "process_local"
    assert _relative_l2(distributed.run_result.state.distribution, single.run_result.state.distribution) <= ORACLE_TOLERANCE
    assert _relative_l2(distributed.run_result.state.fields.phi, single.run_result.state.fields.phi) <= ORACLE_TOLERANCE
    assert _relative_l2(distributed.run_result.state.fields.apar, single.run_result.state.fields.apar) <= ORACLE_TOLERANCE
    assert (tmp_path / "distributed" / "genejax_refactor_run_summary.json").exists()
    assert (tmp_path / "distributed" / "rank_00000" / "part_1" / "checkpoint_1.nc").exists()
    assert (tmp_path / "distributed" / "rank_00000" / "manifest.json").exists()
    with (tmp_path / "distributed" / "genejax_refactor_run_summary.json").open(encoding="utf-8") as handle:
        summary = json.load(handle)
    assert summary["rank_manifests"] == [str(tmp_path / "distributed" / "rank_00000" / "manifest.json")]


def test_run_request_sharding_aliases_normalize(tmp_path: Path) -> None:
    params = _write_case(tmp_path)

    assert RunRequest.from_paths(params, field_solver="direct", sharding="vp").sharding == "v_parallel"
    assert RunRequest.from_paths(params, field_solver="direct", sharding="sp").sharding == "species"


def test_jax_sharded_restart_continues_from_global_checkpoint(tmp_path: Path) -> None:
    pytest.importorskip("jax")
    params = _write_case(tmp_path, n_timesteps=1)
    first = run_case(
        RunRequest.from_paths(
            params,
            output_dir=tmp_path / "first",
            field_solver="direct",
            sharding="phi",
            distributed_backend="jax",
        )
    )

    restart_params = _write_case(tmp_path, n_timesteps=1, start_from_checkpoint=True)
    restarted = run_case(
        RunRequest.from_paths(
            restart_params,
            output_dir=tmp_path / "restart",
            field_solver="direct",
            sharding="phi",
            distributed_backend="jax",
            restart_dir=first.output_dir,
        )
    )
    reference_params = _write_case(tmp_path, n_timesteps=2)
    reference = run_case(
        RunRequest.from_paths(reference_params, output_dir=tmp_path / "reference", field_solver="direct")
    )

    assert restarted.run_result.state.step == 2
    assert _relative_l2(restarted.run_result.state.distribution, reference.run_result.state.distribution) <= ORACLE_TOLERANCE
    assert _relative_l2(restarted.run_result.state.fields.phi, reference.run_result.state.fields.phi) <= ORACLE_TOLERANCE
    assert _relative_l2(restarted.run_result.state.fields.apar, reference.run_result.state.fields.apar) <= ORACLE_TOLERANCE


@pytest.mark.parametrize("axis", ["phi", "species", "v_parallel", "mu"])
def test_process_local_restart_reads_shard_and_legacy_global_hyperslab(tmp_path: Path, axis: str) -> None:
    params = _write_case(tmp_path / "case", n_timesteps=0, n_phi=4, n_mu=4)
    request = RunRequest.from_paths(params, output_dir=tmp_path / "global", field_solver="direct", sharding=axis)
    static_model = build_static_model_from_request(request)
    global_state = allocate_initial_state_from_request(request, static_model)
    run_result = RuntimeRunResult(state=global_state)
    report = RuntimeReport(final_step=0, final_time=0.0, step_count=0, event_count=0)
    write_run_outputs(request, global_state, run_result, report)

    context = process_local_context(
        {"phi": 4, "species": 2, "mesh": 9, "v_parallel": 8, "mu": 4},
        axis=axis,
        process_index=1,
        process_count=2,
        primary_writer=False,
    )
    local_state = allocate_initial_state_from_request(request, static_model, process_context=context)
    sharded_request = RunRequest.from_paths(
        params,
        output_dir=tmp_path / "sharded",
        field_solver="direct",
        sharding=axis,
        output_distribution="sharded",
    )
    write_initial_outputs(sharded_request, local_state, process_context=context)

    restart_params = _write_case(tmp_path / "restart", n_timesteps=0, n_phi=4, n_mu=4, start_from_checkpoint=True)
    legacy_restart = RunRequest.from_paths(
        restart_params,
        output_dir=tmp_path / "legacy_restart",
        field_solver="direct",
        sharding=axis,
        restart_dir=request.paths.output_dir,
    )
    sharded_restart = RunRequest.from_paths(
        restart_params,
        output_dir=tmp_path / "sharded_restart",
        field_solver="direct",
        sharding=axis,
        restart_dir=sharded_request.paths.output_dir,
    )
    legacy_state = allocate_initial_state_from_request(legacy_restart, static_model, process_context=context)
    sharded_state = allocate_initial_state_from_request(sharded_restart, static_model, process_context=context)
    start, end = context.process_local_slice

    expected = _slice_distribution_axis(global_state.distribution, axis, start, end)
    np.testing.assert_allclose(legacy_state.distribution, expected)
    np.testing.assert_allclose(sharded_state.distribution, expected)


def test_process_local_runtime_paths_do_not_all_gather_distribution_source() -> None:
    root = Path(__file__).resolve().parents[1]
    source = "\n".join(
        (
            (root / "src" / "genejax_refactor" / "workflows" / "execution.py").read_text(encoding="utf-8"),
            (root / "src" / "genejax_refactor" / "timestep" / "process_local_runner.py").read_text(
                encoding="utf-8"
            ),
        )
    )

    assert "jax_process_all_gather_axis_array(\n        state.distribution" not in source
    assert "global_distribution = jax_process_all_gather_axis_array" not in source


def test_phi_source_reduce_keeps_field_sources_local() -> None:
    from genejax_refactor.timestep.process_local_runner import (
        _reduce_or_gather_maxwell_sources,
        _reduce_or_gather_ohm_sources,
    )

    array = np.ones((2, 3), dtype=np.float64)
    maxwell = MaxwellFieldInputs(
        co_qn=array,
        b_qn=array * 2.0,
        b_amps_law=array * 3.0,
        b_bpar=array * 4.0,
    )
    ohm = OhmInputs(lambda_ohm=array * 5.0, b_ohm=array * 6.0)

    assert _reduce_or_gather_maxwell_sources(maxwell, axis="phi", process_count=4) is maxwell
    assert _reduce_or_gather_ohm_sources(ohm, axis="phi", process_count=4) is ohm


def test_process_local_source_reduce_uses_replicated_field_solve_without_broadcast() -> None:
    root = Path(__file__).resolve().parents[1]
    source = (root / "src" / "genejax_refactor" / "timestep" / "process_local_runner.py").read_text(
        encoding="utf-8"
    )

    assert "_broadcast_field_outputs" not in source
    assert "jax_broadcast_from_primary" not in source


def test_process_local_ohm_helper_returns_ohm_inputs() -> None:
    jnp = pytest.importorskip("jax.numpy")
    from genejax_refactor.timestep.process_local_runner import _compute_local_ohm_inputs

    n_phi, n_species, n_mesh, n_vp, n_mu = 2, 2, 3, 5, 2
    pre_dynamic = jnp.ones((n_phi, n_species, n_mesh, n_vp, n_mu), dtype=jnp.float64)
    dfdvp = jnp.ones_like(pre_dynamic) * 0.5
    arrays = {
        "lambda_prefactors": jnp.ones((n_species,), dtype=jnp.float64),
        "b_prefactors": jnp.ones((n_species,), dtype=jnp.float64),
        "prefac_bps": jnp.ones((n_species,), dtype=jnp.float64),
        "abs_b": jnp.ones((n_phi, n_mesh), dtype=jnp.float64),
        "curl_normb_y": jnp.zeros((n_phi, n_mesh), dtype=jnp.float64),
        "is_compute": jnp.ones((n_phi, n_mesh), dtype=jnp.float64),
        "not_in_target": jnp.ones((n_phi, n_mesh), dtype=jnp.float64),
        "vp": jnp.linspace(-1.0, 1.0, n_vp, dtype=jnp.float64),
        "vp_weights": jnp.ones((n_vp,), dtype=jnp.float64),
        "mu_weights": jnp.ones((n_mu,), dtype=jnp.float64),
    }

    ohm = _compute_local_ohm_inputs(pre_dynamic, pre_dynamic, dfdvp, arrays)

    assert ohm.lambda_ohm.shape == (n_phi, n_mesh)
    assert ohm.b_ohm.shape == (n_phi, n_mesh)


def test_non_primary_writer_does_not_create_output_directory(tmp_path: Path) -> None:
    params = _write_case(tmp_path)
    request = RunRequest.from_paths(params, output_dir=tmp_path / "non_primary", field_solver="direct")
    distribution = np.zeros((1, 1, 1, 1, 1), dtype=np.float64)
    fields = FieldState(
        phi=np.zeros((1, 1), dtype=np.float64),
        apar=np.zeros((1, 1), dtype=np.float64),
        bpar=np.zeros((1, 1), dtype=np.float64),
        epar=np.zeros((1, 1), dtype=np.float64),
    )
    state = DynamicState(time=0.0, step=0, distribution=distribution, fields=fields)
    run_result = RuntimeRunResult(state=state)
    report = RuntimeReport(final_step=0, final_time=0.0, step_count=0, event_count=0)

    manifest = write_run_outputs(request, state, run_result, report, primary_writer=False)

    assert manifest == ()
    assert not request.paths.output_dir.exists()


def test_append_em_fields_recreates_stale_mesh_shape(tmp_path: Path) -> None:
    path = tmp_path / "em_fields.nc"
    with Dataset(path, "w") as ds:
        ds.createDimension("dim_time", None)
        ds.createDimension("dim_phi", 8)
        ds.createDimension("dim_RZ", 2142)
        ds.createVariable("time", "f8", ("dim_time",))
        ds.createVariable("es_pot", "f8", ("dim_time", "dim_phi", "dim_RZ"))
        ds.createVariable("A_par", "f8", ("dim_time", "dim_phi", "dim_RZ"))
        ds.createVariable("B_par", "f8", ("dim_time", "dim_phi", "dim_RZ"))
        ds["time"][0] = -1.0
    state = _state_with_field_shape(n_phi=8, n_mesh=2167, time=0.25)

    _append_em_fields(path, state)

    with Dataset(path) as ds:
        assert len(ds.dimensions["dim_time"]) == 1
        assert len(ds.dimensions["dim_phi"]) == 8
        assert len(ds.dimensions["dim_RZ"]) == 2167
        assert ds["time"][0] == pytest.approx(0.25)
        np.testing.assert_allclose(ds["es_pot"][0], state.fields.phi)
        np.testing.assert_allclose(ds["A_par"][0], state.fields.apar)
        np.testing.assert_allclose(ds["B_par"][0], state.fields.bpar)


def test_append_time_only_recreates_stale_mesh_shape(tmp_path: Path) -> None:
    path = tmp_path / "mom_2d.nc"
    with Dataset(path, "w") as ds:
        ds.createDimension("dim_time", None)
        ds.createDimension("dim_phi", 8)
        ds.createDimension("dim_RZ", 2142)
        ds.createVariable("time", "f8", ("dim_time",))
        ds["time"][0] = -1.0
    state = _state_with_field_shape(n_phi=8, n_mesh=2167, time=0.5)

    _append_time_only(path, state, n_mesh=2167, n_phi=8)

    with Dataset(path) as ds:
        assert len(ds.dimensions["dim_time"]) == 1
        assert len(ds.dimensions["dim_phi"]) == 8
        assert len(ds.dimensions["dim_RZ"]) == 2167
        assert ds["time"][0] == pytest.approx(0.5)


def test_tcv_direct_field_solve_matches_current_genejax_checkpoint() -> None:
    root = Path(__file__).resolve().parents[2]
    params = root / "data" / "audit_ref" / "default" / "params_in.txt"
    request = RunRequest.from_paths(
        params,
        mesh=root / "data" / "audit_ref" / "default" / "mesh.nc",
        equilibrium=root / "data" / "audit_ref" / "default" / "TCV-X21.nc",
        field_solver="direct",
    )
    static_model = build_static_model_from_request(request)
    state = allocate_initial_state_from_request(request, static_model)
    state = replace(
        state,
        distribution=_load_genejax_checkpoint_distribution(
            root
            / "case"
            / "genejax_tcv_direct_1level"
            / "genejax_run_direct_10step"
            / "part_2"
            / "checkpoint_1.nc"
        ),
    )

    state = solve_fields_for_state(static_model, state)
    expected = _load_genejax_em_fields(
        root / "case" / "genejax_tcv_direct_1level" / "genejax_run_direct_10step" / "part_2" / "em_fields.nc",
        time_index=9,
    )

    assert _relative_l2(state.fields.phi, expected["phi"]) <= ORACLE_TOLERANCE
    assert _relative_l2(state.fields.apar, expected["apar"]) <= ORACLE_TOLERANCE


def test_tcv_direct_initial_field_solve_matches_live_genejax_oracle() -> None:
    root = Path(__file__).resolve().parents[2]
    params = root / "data" / "audit_ref" / "default" / "params_in.txt"
    mesh = root / "data" / "audit_ref" / "default" / "mesh.nc"
    equilibrium = root / "data" / "audit_ref" / "default" / "TCV-X21.nc"
    request = RunRequest.from_paths(
        params,
        mesh=mesh,
        equilibrium=equilibrium,
        field_solver="direct",
    )
    static_model = build_static_model_from_request(request)
    state = allocate_initial_state_from_request(request, static_model)
    expected = _run_live_genejax_initial_state(params=params, mesh=mesh, equilibrium=equilibrium, n_phi=8)

    assert _relative_l2(state.distribution, expected["distribution"]) <= ORACLE_TOLERANCE
    state = solve_fields_for_state(static_model, replace(state, distribution=expected["distribution"]))

    assert _relative_l2(state.fields.phi, expected["phi"]) <= ORACLE_TOLERANCE
    assert _relative_l2(state.fields.apar, expected["apar"]) <= ORACLE_TOLERANCE


def test_tcv_direct_full_rk_one_step_matches_live_genejax_oracle(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    params = root / "data" / "audit_ref" / "default" / "params_in.txt"
    mesh = root / "data" / "audit_ref" / "default" / "mesh.nc"
    equilibrium = root / "data" / "audit_ref" / "default" / "TCV-X21.nc"
    request = RunRequest.from_paths(
        params,
        mesh=mesh,
        equilibrium=equilibrium,
        output_dir=tmp_path / "refactor_run",
        field_solver="direct",
    )
    artifacts = run_case(request)
    expected = _run_live_genejax_one_step(params=params, mesh=mesh, equilibrium=equilibrium)

    assert _relative_l2(artifacts.run_result.state.distribution, expected["distribution"]) <= ORACLE_TOLERANCE
    assert _relative_l2(artifacts.run_result.state.fields.phi, expected["phi"]) <= ORACLE_TOLERANCE
    assert _relative_l2(artifacts.run_result.state.fields.apar, expected["apar"]) <= ORACLE_TOLERANCE


@pytest.mark.milestone
def test_tcv_direct_10step_genex_milestone_gate(tmp_path: Path) -> None:
    if os.environ.get("GENEJAX_REFACTOR_GENEX_MILESTONE") != "1":
        pytest.skip("set GENEJAX_REFACTOR_GENEX_MILESTONE=1 to run the 10-step GENEX direct milestone")
    root = Path(__file__).resolve().parents[2]
    case_root = root / "case" / "genex_tcv_direct_1level"
    params = case_root / "params_in.txt"
    request = RunRequest.from_paths(
        params,
        mesh=case_root / "mesh.nc",
        equilibrium=case_root / "TCV-X21.nc",
        output_dir=tmp_path / "refactor_run_genex_direct_10step",
        field_solver="direct",
    )

    artifacts = run_case(request)
    reference_checkpoint = case_root / "part_2" / "checkpoint_1.nc"
    reference_fields = case_root / "part_2" / "em_fields.nc"
    part = artifacts.output_dir / "part_2"

    assert artifacts.run_result.state.step == 10
    assert np.all(np.isfinite(artifacts.run_result.state.distribution))
    assert np.all(np.isfinite(artifacts.run_result.state.fields.phi))
    assert np.all(np.isfinite(artifacts.run_result.state.fields.apar))
    _assert_genejax_style_checkpoint(part / "checkpoint_1.nc", expected_state=artifacts.run_result.state)
    _assert_genejax_style_em_fields(
        part / "em_fields.nc",
        expected_states=tuple(step.state for step in artifacts.run_result.step_results),
    )
    written_checkpoint = _load_checkpoint_distribution(part / "checkpoint_1.nc")
    written_fields = _load_em_fields(part / "em_fields.nc", time_index=9)
    _assert_field_close(
        "written_checkpoint",
        written_checkpoint,
        artifacts.run_result.state.distribution,
        tolerance=ORACLE_TOLERANCE,
    )
    _assert_field_close("written_phi", written_fields["phi"], artifacts.run_result.state.fields.phi, tolerance=ORACLE_TOLERANCE)
    _assert_field_close(
        "written_apar",
        written_fields["apar"],
        artifacts.run_result.state.fields.apar,
        tolerance=ORACLE_TOLERANCE,
    )
    _assert_genex_reference_surface(reference_checkpoint, reference_fields)
    assert _netcdf_time_len(reference_checkpoint) > 0
    expected_distribution = _load_checkpoint_distribution(reference_checkpoint)
    _assert_field_close(
        "distribution",
        artifacts.run_result.state.distribution,
        expected_distribution,
        tolerance=ORACLE_TOLERANCE,
    )
    assert _netcdf_time_len(reference_fields) >= artifacts.run_result.state.step
    expected_fields = _load_em_fields(reference_fields, time_index=artifacts.run_result.state.step - 1)
    _assert_field_close("phi", artifacts.run_result.state.fields.phi, expected_fields["phi"], tolerance=ORACLE_TOLERANCE)
    _assert_field_close(
        "apar",
        artifacts.run_result.state.fields.apar,
        expected_fields["apar"],
        tolerance=ORACLE_TOLERANCE,
    )


def _write_case(
    tmp_path: Path,
    *,
    n_timesteps: int = 1,
    n_phi: int = 4,
    n_vp: int = 8,
    n_mu: int = 3,
    scheme: str = "rk4",
    start_from_checkpoint: bool = False,
    deterministic_noise: bool = False,
    use_canonical_maxw: bool = False,
) -> Path:
    tmp_path.mkdir(parents=True, exist_ok=True)
    _write_mesh(tmp_path / "mesh.nc", n_phi=n_phi)
    (tmp_path / "Mini.nc").write_text("", encoding="utf-8")
    (tmp_path / "params_ions.txt").write_text(_species_params("ions"), encoding="utf-8")
    (tmp_path / "params_electrons.txt").write_text(_species_params("electrons"), encoding="utf-8")
    params = tmp_path / "params_in.txt"
    params.write_text(
        _params_in(
            n_timesteps=n_timesteps,
            n_phi=n_phi,
            n_vp=n_vp,
            n_mu=n_mu,
            scheme=scheme,
            start_from_checkpoint=start_from_checkpoint,
            deterministic_noise=deterministic_noise,
            use_canonical_maxw=use_canonical_maxw,
        ),
        encoding="utf-8",
    )
    return params


def _write_one_step_gmg_case(tmp_path: Path, *, case_root: Path) -> Path:
    for name in ("params_ions.txt", "params_electrons.txt"):
        (tmp_path / name).write_text((case_root / name).read_text(encoding="utf-8"), encoding="utf-8")
    params = tmp_path / "params_in.txt"
    text = (case_root / "params_in.txt").read_text(encoding="utf-8")
    text = text.replace("n_timesteps             = 10", "n_timesteps             = 1 ")
    params.write_text(text, encoding="utf-8")
    return params


def _initial_state_for_request(request: RunRequest):
    static_model = build_static_model_from_request(request)
    return solve_fields_for_state(static_model, allocate_initial_state_from_request(request, static_model))


def _state_with_field_shape(*, n_phi: int, n_mesh: int, time: float) -> DynamicState:
    field = np.arange(n_phi * n_mesh, dtype=np.float64).reshape(n_phi, n_mesh)
    fields = FieldState(
        phi=field,
        apar=field + 1.0,
        bpar=field + 2.0,
        epar=field + 3.0,
    )
    distribution = np.zeros((n_phi, 1, n_mesh, 1, 1), dtype=np.float64)
    return DynamicState(time=time, step=0, distribution=distribution, fields=fields)


def _load_genejax_checkpoint_distribution(path: Path) -> np.ndarray:
    return _load_checkpoint_distribution(path)


def _load_checkpoint_distribution(path: Path) -> np.ndarray:
    with Dataset(path) as ds:
        raw = np.asarray(ds["dist_func"][0], dtype=np.float64)
    return raw.transpose(3, 0, 4, 2, 1)


def _load_genejax_em_fields(path: Path, *, time_index: int) -> dict[str, np.ndarray]:
    return _load_em_fields(path, time_index=time_index)


def _load_em_fields(path: Path, *, time_index: int) -> dict[str, np.ndarray]:
    with Dataset(path) as ds:
        return {
            "phi": np.asarray(ds["es_pot"][time_index], dtype=np.float64),
            "apar": np.asarray(ds["A_par"][time_index], dtype=np.float64),
        }


def _netcdf_time_len(path: Path) -> int:
    with Dataset(path) as ds:
        return len(ds.dimensions["dim_time"])


def _assert_genex_reference_surface(checkpoint: Path, em_fields: Path) -> None:
    with Dataset(checkpoint) as ds:
        assert ds["dist_func"].dimensions == ("dim_time", "dim_sp", "dim_mu", "dim_vp", "dim_phi", "dim_RZ")
        assert len(ds.dimensions["dim_RZ"]) == 5194
        assert len(ds.dimensions["dim_phi"]) == 8
    with Dataset(em_fields) as ds:
        assert ds["es_pot"].dimensions == ("dim_time", "dim_phi", "dim_RZ")
        assert ds["A_par"].dimensions == ("dim_time", "dim_phi", "dim_RZ")
        assert len(ds.dimensions["dim_RZ"]) == 5194
        assert len(ds.dimensions["dim_phi"]) == 8


def _run_live_genejax_one_step(*, params: Path, mesh: Path, equilibrium: Path) -> dict[str, np.ndarray]:
    return _run_live_genejax_steps(params=params, mesh=mesh, equilibrium=equilibrium, n_phi=8)


def _run_live_genejax_initial_state(*, params: Path, mesh: Path, equilibrium: Path, n_phi: int) -> dict[str, np.ndarray]:
    import jax.numpy as jnp
    from genejax.jax.initialization import build_initial_distribution
    from genejax.jax.integrator import make_solver_state, solve_fields_for_state
    from genejax.jax.types import JaxState
    from genejax.workflows.context import build_static_context_from_ref
    from genejax.workflows.jax_runtime import build_jax_static_context

    current_host = build_static_context_from_ref(params_path=params, mesh_path=mesh, equilibrium_path=equilibrium)
    current_static = build_jax_static_context(current_host, n_phi=n_phi)
    distribution = build_initial_distribution(current_static)
    n_mesh = int(distribution.shape[2])
    zero_field = jnp.zeros((n_phi, n_mesh), dtype=jnp.float64)
    state = JaxState(
        time=jnp.asarray(0.0),
        step_index=jnp.asarray(0),
        phi=zero_field,
        apar=zero_field,
        bpar=zero_field,
        f=distribution,
    )
    solver_state = make_solver_state(field_solver="direct", ohms_law_backend="direct")
    state, _diagnostics = solve_fields_for_state(state, current_static, solver_state)
    return {
        "distribution": np.asarray(state.f, dtype=np.float64),
        "phi": np.asarray(state.phi, dtype=np.float64),
        "apar": np.asarray(state.apar, dtype=np.float64),
    }


def _run_live_genejax_steps(*, params: Path, mesh: Path, equilibrium: Path, n_phi: int) -> dict[str, np.ndarray]:
    import jax.numpy as jnp
    from genejax.jax.initialization import build_initial_distribution
    from genejax.jax.integrator import make_solver_state, rk4_step, solve_fields_for_state
    from genejax.jax.types import JaxState
    from genejax.workflows.context import build_static_context_from_ref
    from genejax.workflows.jax_runtime import build_jax_static_context

    current_host = build_static_context_from_ref(params_path=params, mesh_path=mesh, equilibrium_path=equilibrium)
    current_static = build_jax_static_context(current_host, n_phi=n_phi)
    distribution = build_initial_distribution(current_static)
    n_mesh = int(distribution.shape[2])
    zero_field = jnp.zeros((n_phi, n_mesh), dtype=jnp.float64)
    state = JaxState(
        time=jnp.asarray(0.0),
        step_index=jnp.asarray(0),
        phi=zero_field,
        apar=zero_field,
        bpar=zero_field,
        f=distribution,
    )
    solver_state = make_solver_state(field_solver="direct", ohms_law_backend="direct")
    state, _diagnostics = solve_fields_for_state(state, current_static, solver_state)
    next_state = state
    for _ in range(int(current_host.run.time_loop.n_timesteps)):
        next_state, _step_diagnostics = rk4_step(next_state, current_static, solver_state)
    return {
        "distribution": np.asarray(next_state.f, dtype=np.float64),
        "phi": np.asarray(next_state.phi, dtype=np.float64),
        "apar": np.asarray(next_state.apar, dtype=np.float64),
    }


def _relative_l2(actual, expected) -> float:
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    return float(np.linalg.norm(actual - expected) / max(np.linalg.norm(expected), 1.0e-300))


def _slice_distribution_axis(distribution, axis: str, start: int, end: int):
    axis_index = {
        "phi": 0,
        "species": 1,
        "v_parallel": 3,
        "mu": 4,
    }[axis]
    selectors = [slice(None)] * 5
    selectors[axis_index] = slice(int(start), int(end))
    return np.asarray(distribution)[tuple(selectors)]


def _field_comparison(actual, expected) -> dict[str, float]:
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    return {
        "relative_l2": _relative_l2(actual, expected),
        "maxabs": float(np.max(np.abs(actual - expected))),
    }


def _assert_field_close(name: str, actual, expected, *, tolerance: float) -> None:
    metrics = _field_comparison(actual, expected)
    assert metrics["relative_l2"] <= tolerance, f"{name} comparison failed: {metrics}"


class _PreDynamic:
    def __init__(self, value):
        self.pre_dynamic = value


def _assert_genejax_style_checkpoint(path: Path, *, expected_state) -> None:
    distribution = np.asarray(expected_state.distribution, dtype=np.float64)
    n_phi, n_species, n_mesh, n_vp, n_mu = distribution.shape
    with Dataset(path) as ds:
        assert {name: len(dim) for name, dim in ds.dimensions.items()} == {
            "dim_time": 1,
            "dim_RZ": n_mesh,
            "dim_phi": n_phi,
            "dim_vp": n_vp,
            "dim_mu": n_mu,
            "dim_sp": n_species,
            "dim_bound": 5,
        }
        assert ds["dist_func"].dimensions == ("dim_time", "dim_sp", "dim_mu", "dim_vp", "dim_phi", "dim_RZ")
        np.testing.assert_array_equal(np.asarray(ds["lb_stripped"][:]), np.asarray([1, 1, 1, 1, 1]))
        np.testing.assert_array_equal(
            np.asarray(ds["ub_stripped"][:]),
            np.asarray([n_mesh, n_phi, n_vp, n_mu, n_species]),
        )
        np.testing.assert_allclose(np.asarray(ds["time"][:]), np.asarray([expected_state.time]))
        np.testing.assert_allclose(
            np.asarray(ds["dist_func"][0], dtype=np.float64),
            distribution.transpose(1, 4, 3, 0, 2),
        )


def _assert_genejax_style_em_fields(path: Path, *, expected_states: tuple) -> None:
    with Dataset(path) as ds:
        assert ds["es_pot"].dimensions == ("dim_time", "dim_phi", "dim_RZ")
        assert ds["A_par"].dimensions == ("dim_time", "dim_phi", "dim_RZ")
        assert len(ds.dimensions["dim_time"]) == len(expected_states)
        times = np.asarray([state.time for state in expected_states], dtype=np.float64)
        np.testing.assert_allclose(np.asarray(ds["time"][:]), times)
        np.testing.assert_allclose(
            np.asarray(ds["es_pot"][:], dtype=np.float64),
            np.stack([np.asarray(state.fields.phi, dtype=np.float64) for state in expected_states], axis=0),
        )
        np.testing.assert_allclose(
            np.asarray(ds["A_par"][:], dtype=np.float64),
            np.stack([np.asarray(state.fields.apar, dtype=np.float64) for state in expected_states], axis=0),
        )


def _write_mesh(path: Path, *, n_phi: int = 4) -> None:
    with Dataset(path, "w") as ds:
        ds.createDimension("dim_phi", n_phi)
        ds.createDimension("dim_RZ", 9)
        rz = ds.createGroup("RZ_grid")
        magnetic = ds.createGroup("magnetic_field")
        magnetic.setncattr("psi_lo", 0.0)
        magnetic.setncattr("psi_up", 1.0)
        magnetic.setncattr("absB_max", 1.0)
        parcon = ds.createGroup("parcon")
        for group, names in (
            (rz, ("R", "jacobian", "not_ghost")),
            (magnetic, ("rho", "psi", "absB", "normb_tor", "curl_normb_y")),
            (parcon, ("not_in_target",)),
        ):
            for name in names:
                variable = group.createVariable(name, "f8", ("dim_phi", "dim_RZ"))
                variable[:] = np.ones((n_phi, 9), dtype=np.float64)
        magnetic.variables["rho"][:] = np.linspace(0.8, 0.95, n_phi * 9).reshape(n_phi, 9)
        magnetic.variables["psi"][:] = magnetic.variables["rho"][:] ** 2
        magnetic.variables["normb_tor"][:] = np.full((n_phi, 9), 0.8, dtype=np.float64)
        magnetic.variables["curl_normb_y"][:] = np.zeros((n_phi, 9), dtype=np.float64)
        rz.variables["R"][:] = np.broadcast_to(np.linspace(0.8, 1.2, 9), (n_phi, 9))
        parcon.variables["not_in_target"][:] = np.zeros((n_phi, 9), dtype=np.float64)
        multigrid = ds.createGroup("multigrid").createGroup("multigrid_plane001")
        level = multigrid.createGroup("mesh_lvl_001")
        level.setncattr("spacing_f", 1.0)
        level.createDimension("n_points", 9)
        cart_i = np.asarray([0, 1, 2, 0, 1, 2, 0, 1, 2], dtype=np.int32)
        cart_j = np.asarray([0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int32)
        pinfo = np.asarray([2, 2, 2, 2, 1, 2, 2, 2, 2], dtype=np.int32)
        for name, values in (("cart_i", cart_i), ("cart_j", cart_j), ("pinfo", pinfo)):
            variable = level.createVariable(name, "i4", ("n_points",))
            variable[:] = values


def _params_in(
    *,
    n_timesteps: int,
    n_phi: int = 4,
    n_vp: int = 8,
    n_mu: int = 3,
    scheme: str,
    start_from_checkpoint: bool = False,
    deterministic_noise: bool = False,
    use_canonical_maxw: bool = False,
) -> str:
    checkpoint_flag = ".true." if start_from_checkpoint else ".false."
    canonical_flag = ".true." if use_canonical_maxw else ".false."
    initial_condition = (
        """
&params_initial_condition
  initial_perturbation = 'deterministic_noise'
  use_canonical_maxw = .false.
  noise_level = 1.0e-3
  noise_seed = 7
/
"""
        if deterministic_noise
        else f"""
&params_initial_condition
  initial_perturbation = 'none'
  use_canonical_maxw = {canonical_flag}
  noise_level = 0.0
  noise_seed = 1
/
"""
    )
    return f"""
&params_mesh
  n_points_phi = {n_phi}
  n_points_vp = {n_vp}
  n_points_mu = {n_mu}
  n_points_sp = 2
  length_vp = 4.0
  length_mu = 8.0
  quad_type_vp = 'simpson'
  grid_type_mu = 'gauss-laguerre'
  n_levels = 1
/
&equi_numerical_params
  equilibrium_case = 'Mini'
  path_to_netcdf = '.'
/
&params_species
  names = 'ions', 'electrons'
  masses = 2.0, 0.0005486
  charges = 1.0, -1.0
/
&params_time_loop
  dt = 0.001
  n_timesteps = {n_timesteps}
  steps_diagnostics = 1
  steps_checkpoint = 1
  time_stepping_scheme = '{scheme}'
  start_from_checkpoint = {checkpoint_flag}
/
{initial_condition}
"""


def _species_params(name: str) -> str:
    return f"""
&params_species_config
  profile_type_dens = 'sine'
  profile_type_temp = 'sine'
  density = 1.0
  temperature = 1.0
  dist_initial_type = 'maxw'
/
&params_profile_sine_dens
  rho_min = 0.8
  rho_max = 0.95
  amp_min = 0.5
  amp_max = 1.5
/
&params_profile_sine_temp
  rho_min = 0.8
  rho_max = 0.95
  amp_min = 1.0
  amp_max = 2.0
/
! {name}
"""
