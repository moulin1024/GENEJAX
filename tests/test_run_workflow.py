from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from netCDF4 import Dataset

from genejax.runtime import RuntimeReport, RuntimeRunResult
from genejax.state import DynamicState, FieldState
from genejax.workflows import (
    RunRequest,
    allocate_initial_state_from_request,
    build_static_model_from_request,
    run_case,
    solve_fields_for_state,
)
from genejax.workflows.output import write_run_outputs

ORACLE_TOLERANCE = 1.0e-10


def test_run_request_rejects_unimplemented_distributed_solver(tmp_path: Path) -> None:
    params = _write_case(tmp_path)

    with pytest.raises(ValueError, match="field_solve_distribution"):
        RunRequest.from_paths(params, field_solve_distribution="distributed_solver")


def test_run_request_rejects_distributed_jax_mode_without_jax_backend(tmp_path: Path) -> None:
    params = _write_case(tmp_path)

    with pytest.raises(ValueError, match="requires distributed_backend='jax'"):
        RunRequest.from_paths(
            params,
            field_solver="hypre",
            sharding="phi_species",
            jax_mode="distributed",
        )


def test_run_request_guardrails_reject_retired_and_invalid_modes(tmp_path: Path) -> None:
    params = _write_case(tmp_path)

    for axis in ("phi", "vp", "mu", "sp", "v_parallel", "species"):
        with pytest.raises(ValueError, match="unsupported sharding mode"):
            RunRequest.from_paths(params, field_solver="hypre", sharding=axis)

    with pytest.raises(ValueError, match="requires sharding='phi_species'"):
        RunRequest.from_paths(params, field_solver="hypre", sharding="single", distributed_backend="jax")
    with pytest.raises(ValueError, match="phi_species requires HYPRE"):
        RunRequest.from_paths(
            params,
            field_solver="direct",
            sharding="phi_species",
            distributed_backend="jax",
        )
    with pytest.raises(ValueError, match="phi_species requires the JAX backend"):
        RunRequest.from_paths(
            params,
            field_solver="hypre",
            sharding="phi_species",
            distributed_backend="local",
        )
    with pytest.raises(ValueError, match="memory_mode"):
        RunRequest.from_paths(params, field_solver="hypre", memory_mode="legacy")
    with pytest.raises(ValueError, match="profiling requires HYPRE"):
        RunRequest.from_paths(params, field_solver="direct", profile=True)


def test_run_case_emits_events_report_and_outputs(tmp_path: Path) -> None:
    params = _write_case(tmp_path, n_timesteps=1)
    request = RunRequest.from_paths(params, output_dir=tmp_path / "out", field_solver="direct")

    artifacts = run_case(request)

    assert artifacts.report.final_step == 1
    assert artifacts.report.step_count == 1
    assert (tmp_path / "out" / "events.json").exists()
    assert (tmp_path / "out" / "genejax_run_summary.json").exists()
    assert (tmp_path / "out" / "part_1" / "checkpoint_1.nc").exists()
    assert (tmp_path / "out" / "part_1" / "diagnostics.json").exists()
    assert (tmp_path / "out" / "part_1" / "em_fields.nc").exists()
    assert (tmp_path / "out" / "part_1" / "mom_0d.nc").exists()
    assert (tmp_path / "out" / "part_1" / "mom_2d.nc").exists()
    assert (tmp_path / "out" / "part_2" / "checkpoint_1.nc").exists()
    assert (tmp_path / "out" / "part_2" / "diagnostics.json").exists()
    assert (tmp_path / "out" / "part_2" / "em_fields.nc").exists()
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


def test_run_request_rejects_non_rk4(tmp_path: Path) -> None:
    params = _write_case(tmp_path, scheme="euler")

    with pytest.raises(ValueError, match="rk4"):
        RunRequest.from_paths(params)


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
        ),
        encoding="utf-8",
    )
    return params


def _initial_state_for_request(request: RunRequest):
    static_model = build_static_model_from_request(request)
    return solve_fields_for_state(static_model, allocate_initial_state_from_request(request, static_model))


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
        parcon = ds.createGroup("parcon")
        for group, names in (
            (rz, ("jacobian", "not_ghost")),
            (magnetic, ("rho", "absB", "curl_normb_y")),
            (parcon, ("not_in_target",)),
        ):
            for name in names:
                variable = group.createVariable(name, "f8", ("dim_phi", "dim_RZ"))
                variable[:] = np.ones((n_phi, 9), dtype=np.float64)
        magnetic.variables["rho"][:] = np.linspace(0.8, 0.95, n_phi * 9).reshape(n_phi, 9)
        magnetic.variables["curl_normb_y"][:] = np.zeros((n_phi, 9), dtype=np.float64)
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
) -> str:
    checkpoint_flag = ".true." if start_from_checkpoint else ".false."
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
        else ""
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


@pytest.mark.parametrize(
    ("solver", "sharding", "backend"),
    [("direct", "single", "local"), ("hypre", "phi_species", "jax")],
)
def test_prescribed_sources_reject_unsupported_execution(
    tmp_path: Path,
    solver: str,
    sharding: str,
    backend: str,
) -> None:
    params = _write_case(tmp_path, n_timesteps=0)
    request = RunRequest.from_paths(
        params,
        field_solver=solver,
        sharding=sharding,
        distributed_backend=backend,
    )
    with pytest.raises(ValueError, match="prescribed sources currently require single-layout HYPRE"):
        run_case(request, source_factory=lambda model: None)
