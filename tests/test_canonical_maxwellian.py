"""Independent reference and workflow tests for canonical Maxwellian initialization."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from netCDF4 import Dataset

from genejax.io.state import (
    CollisionConfig,
    FieldSolveConfig,
    GpuOffloadConfig,
    GyrokineticSystemConfig,
    InitialConditionConfig,
    MeshConfig,
    NormalizationConfig,
    NumericalEquilibriumConfig,
    NumericalSchemeConfig,
    ProfileConfig,
    RunConfig,
    SineProfileConfig,
    SpeciesConfig,
    TimeLoopConfig,
    VelocityGrid,
)
from genejax.mesh.pipeline import generate_mesh_nc
from genejax.workflows import RunRequest, run_case
from genejax.workflows.initial_state import _initial_distribution


def _sine_profile_numpy(rho: np.ndarray, cfg: SineProfileConfig) -> np.ndarray:
    midpoint = 0.5 * (cfg.amp_max + cfg.amp_min)
    amplitude = cfg.amp_max - midpoint
    phase_scale = np.pi / (cfg.rho_max - cfg.rho_min)
    phase_shift = 0.5 * np.pi - phase_scale * cfg.rho_min
    transition = amplitude * np.sin(phase_scale * rho + phase_shift) + midpoint
    return np.where(rho >= cfg.rho_max, cfg.amp_min, np.where(rho <= cfg.rho_min, cfg.amp_max, transition))


def _genex_canonical_reference(
    species: tuple[SpeciesConfig, ...],
    mesh: dict[str, object],
    velocity: VelocityGrid,
    run: RunConfig,
) -> np.ndarray:
    """Direct transcription of GENE-X canonical_psi/canonical_rho + op_set_initial_condition."""
    abs_b = np.asarray(mesh["abs_b"][0], dtype=np.float64)
    not_filler = np.asarray(mesh["not_filler"][0], dtype=np.float64)
    abs_b_max = (
        float(mesh["abs_b_max"])
        if mesh.get("abs_b_max") is not None
        else float(np.max(abs_b[not_filler == 1.0]))
    )
    r_coord = np.asarray(mesh["R"][0], dtype=np.float64)
    normb_tor = np.asarray(mesh["normb_tor"][0], dtype=np.float64)
    curl_normb_y = np.asarray(mesh["curl_normb_y"][0], dtype=np.float64)
    is_core = np.asarray(mesh["is_core"], dtype=np.float64)
    psi_dump_norm = 2.0 * np.pi * run.normalization.l_ref**2 * run.normalization.b_ref
    psi_norm_fac = float(mesh["psi_norm_fac"])
    psi_lo = float(mesh["psi_lo"])
    psi_up = float(mesh["psi_up"])
    psi_base = np.asarray(mesh["psi"][0], dtype=np.float64) * (psi_dump_norm / psi_norm_fac)

    n_sp = len(species)
    n_mesh = abs_b.size
    n_vp = velocity.vp.size
    n_mu = velocity.mu.size
    f = np.zeros((n_sp, n_mesh, n_vp, n_mu), dtype=np.float64)
    charge_density = np.zeros((n_mesh, 2), dtype=np.float64)

    for s_idx, item in enumerate(species):
        prefac = (
            run.normalization.rho_ref
            / run.normalization.l_ref
            / item.charge
            * np.sqrt(2.0 * item.mass * item.temp_scaling)
        )
        for i in range(n_mesh):
            for l_idx in range(n_vp):
                vp_val = float(velocity.vp[l_idx])
                vpw = float(velocity.vp_weights[l_idx])
                for m_idx in range(n_mu):
                    mu_val = float(velocity.mu[m_idx])
                    muw = float(velocity.mu_weights[m_idx])
                    energy_diff = vp_val**2 + mu_val * (abs_b[i] - abs_b_max)
                    if energy_diff > 0.0:
                        vp_sign = -1.0 if vp_val < 0.0 else 1.0
                        vp_bar = vp_sign * np.sqrt(energy_diff)
                    else:
                        vp_bar = 0.0
                    psi_corr = prefac * (normb_tor[i] * r_coord[i] * vp_val - vp_bar)
                    psi_c = psi_base[i] + psi_corr
                    rho_sq = (psi_c - psi_lo) / (psi_up - psi_lo)
                    rho_c = np.sqrt(rho_sq) if rho_sq > 0.0 else 0.0
                    if int(run.mesh.equilibrium_type) == 3 and is_core[i] == 0.0:
                        rho_c = 1.0
                    dens = float(_sine_profile_numpy(np.asarray(rho_c), item.profile.density_sine))
                    temp = float(_sine_profile_numpy(np.asarray(rho_c), item.profile.temperature_sine))
                    temp = temp / item.temp_scaling
                    val = dens * (np.pi * temp) ** -1.5 * np.exp(-(mu_val * abs_b[i] + vp_val**2) / temp)
                    f[s_idx, i, l_idx, m_idx] = val
                    bps = abs_b[i] + prefac * vp_val * curl_normb_y[i]
                    area = vpw * muw * bps * np.pi
                    slot = 0 if item.charge == -1.0 else 1
                    charge_density[i, slot] += val * abs(item.charge) * area

    for s_idx, item in enumerate(species):
        if item.charge == -1.0:
            for i in range(n_mesh):
                if charge_density[i, 0] > np.finfo(np.float64).eps:
                    f[s_idx, i] *= charge_density[i, 1] / charge_density[i, 0]
    return np.broadcast_to(f[None, ...], (int(mesh["n_phi"]), *f.shape)).copy()


def _synthetic_run_and_mesh(*, equilibrium_type: int = 3, use_canonical: bool = True, noise_level: float = 0.0):
    ion_profile = ProfileConfig(
        density_type="sine",
        temperature_type="sine",
        density=1.0,
        temperature=1.0,
        density_sine=SineProfileConfig(rho_min=0.5, rho_max=0.95, amp_min=0.4, amp_max=2.0),
        temperature_sine=SineProfileConfig(rho_min=0.4, rho_max=0.98, amp_min=1.0, amp_max=5.0),
    )
    electron_profile = ProfileConfig(
        density_type="sine",
        temperature_type="sine",
        density=1.0,
        temperature=1.0,
        density_sine=SineProfileConfig(rho_min=0.5, rho_max=0.95, amp_min=0.4, amp_max=2.0),
        temperature_sine=SineProfileConfig(rho_min=0.45, rho_max=0.98, amp_min=1.2, amp_max=6.0),
    )
    species = (
        SpeciesConfig(name="ions", mass=2.0, charge=1.0, temp_scaling=1.5, profile=ion_profile),
        SpeciesConfig(name="electrons", mass=0.05, charge=-1.0, temp_scaling=2.0, profile=electron_profile),
    )
    l_ref = 0.906
    b_ref = 0.929
    r0 = 0.9083228005831631
    axis_btor = 0.9286396338
    psi_dump_norm = 2.0 * np.pi * l_ref**2 * b_ref
    psi_norm_fac = 2.0 * np.pi * r0**2 * axis_btor
    # Decreasing psi from magnetic axis to separatrix, matching TCV-X21.nc.
    psi_axis = 0.11
    psi_sep = 0.0004
    rho_vals = np.array([0.05, 0.55, 0.72, 0.85, 0.92, 1.05, 1.02], dtype=np.float64)
    psi_raw = psi_axis + (psi_sep - psi_axis) * rho_vals**2
    r_vals = np.array([1.00, 0.85, 1.15, 0.78, 1.20, 0.72, 1.25], dtype=np.float64)
    abs_b_vals = np.array([1.02, 1.25, 0.88, 1.42, 0.84, 1.38, 999.0], dtype=np.float64)
    not_filler = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)
    is_core = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    normb_tor = np.array([0.999, 0.992, 0.995, 0.986, 0.991, 0.985, 1.0], dtype=np.float64)
    curl_normb_y = np.array([0.01, -0.02, 0.03, -0.015, 0.025, -0.01, 0.0], dtype=np.float64)
    n_phi = 4
    n_mesh = rho_vals.size

    def tile(arr):
        return np.broadcast_to(arr[None, :], (n_phi, n_mesh)).copy()

    mesh = {
        "n_phi": n_phi,
        "n_mesh": n_mesh,
        "R": tile(r_vals),
        "jacobian": tile(r_vals),
        "rho": tile(rho_vals),
        "psi": tile(psi_raw / psi_dump_norm),
        "psi_norm_fac": psi_norm_fac,
        "psi_lo": psi_axis / psi_norm_fac,
        "psi_up": psi_sep / psi_norm_fac,
        "abs_b": tile(abs_b_vals),
        "normb_tor": tile(normb_tor),
        "curl_normb_y": tile(curl_normb_y),
        "not_in_target": np.ones((n_phi, n_mesh), dtype=np.float64),
        "not_ghost": np.ones((n_phi, n_mesh), dtype=np.float64),
        "not_filler": tile(not_filler),
        "is_core": is_core.copy(),
    }
    vp = np.array([-3.0, -1.5, 0.0, 1.5, 3.0], dtype=np.float64)
    vp_w = np.array([0.5, 1.5, 1.5, 1.5, 0.5], dtype=np.float64)
    mu = np.array([0.0, 1.0, 4.0, 9.0], dtype=np.float64)
    mu_w = np.array([0.5, 1.2, 2.0, 3.0], dtype=np.float64)
    velocity = VelocityGrid(vp=vp, mu=mu, vp_weights=vp_w, mu_weights=mu_w, sqrt_mu=np.sqrt(mu), metadata={})
    run = RunConfig(
        gpu_offload=GpuOffloadConfig(False, 0, False, 0, False),
        normalization=NormalizationConfig(l_ref=l_ref, b_ref=b_ref, t_ref=0.02, n_ref=1.0),
        mesh=MeshConfig(
            equilibrium_type=equilibrium_type,
            spacing_rz=0.01,
            n_points_phi=n_phi,
            n_points_vp=vp.size,
            n_points_mu=mu.size,
            n_points_sp=len(species),
            length_vp=6.0,
            length_mu=18.0,
            quad_type_vp="simpson",
            grid_type_mu="gauss-laguerre",
            n_levels=1,
            int_order=3,
        ),
        numerical_equilibrium=NumericalEquilibriumConfig("synthetic", Path("."), False, None, False, False),
        species=species,
        time_loop=TimeLoopConfig(1.0e-4, 1, 1, 1, "rk4", False),
        gyrokinetic_system=GyrokineticSystemConfig(True, True, False),
        numerical_scheme=NumericalSchemeConfig(0.0, 0.0, 0.0, 0, 0.0, 0, 0.0),
        collisions=CollisionConfig("none", "em", 1.0e-12, 1.0e-12),
        initial_condition=InitialConditionConfig(
            initial_perturbation="deterministic_noise" if noise_level > 0.0 else "none",
            use_canonical_maxw=use_canonical,
            noise_level=noise_level,
            noise_seed=17,
        ),
        field_solve=FieldSolveConfig("GSRB", 15, 1.0e-12),
        metadata={},
    )
    return run, mesh, velocity


def test_canonical_maxwellian_matches_genex_reference_and_quasineutrality():
    run, mesh, velocity = _synthetic_run_and_mesh(equilibrium_type=3, use_canonical=True)
    actual = _initial_distribution(run.species, mesh, velocity, run)
    expected = _genex_canonical_reference(run.species, mesh, velocity, run)
    np.testing.assert_allclose(actual, expected, rtol=1.0e-13, atol=1.0e-14)

    # Core points must break vp -> -vp symmetry due to canonical momentum shift.
    ion_core = actual[0, 0, 1:5]
    rel_asymmetry = np.max(np.abs(ion_core[:, 0, :] - ion_core[:, -1, :])) / np.max(ion_core[:, 0, :])
    assert rel_asymmetry > 0.1
    # Outside core (SOL/filler), GENE-X clamps rho = 1.0 so distribution stays even in vp.
    ion_sol = actual[0, 0, 5]
    np.testing.assert_allclose(ion_sol[0, :], ion_sol[-1, :], rtol=1.0e-14, atol=1.0e-15)

    # Verify exact guiding-center quasineutrality across all points.
    abs_b = mesh["abs_b"][0]
    curl = mesh["curl_normb_y"][0]
    w2d = np.pi * velocity.vp_weights[:, None] * velocity.mu_weights[None, :]
    ion_charge = np.zeros(mesh["n_mesh"], dtype=np.float64)
    electron_charge = np.zeros(mesh["n_mesh"], dtype=np.float64)
    for s_idx, item in enumerate(run.species):
        prefac = (
            run.normalization.rho_ref
            / run.normalization.l_ref
            / item.charge
            * np.sqrt(2.0 * item.mass * item.temp_scaling)
        )
        bps = abs_b[:, None, None] + prefac * velocity.vp[None, :, None] * curl[:, None, None]
        moment = abs(item.charge) * np.sum(actual[0, s_idx] * bps * w2d[None, :, :], axis=(1, 2))
        if item.charge < 0.0:
            electron_charge += moment
        else:
            ion_charge += moment
    np.testing.assert_allclose(electron_charge, ion_charge, rtol=1.0e-14, atol=1.0e-15)


def test_canonical_maxwellian_sharding_and_rz_rows_match_global():
    run, mesh, velocity = _synthetic_run_and_mesh(equilibrium_type=3, use_canonical=True, noise_level=1.0e-3)
    full = _initial_distribution(run.species, mesh, velocity, run)

    rows = np.array([1, 4, 5], dtype=np.int64)
    sliced = _initial_distribution(
        run.species,
        mesh,
        velocity,
        run,
        phi_start=1,
        phi_end=3,
        species_start=1,
        species_end=2,
        vp_start=1,
        vp_end=4,
        mu_start=1,
        mu_end=3,
        mesh_rows=rows,
    )
    np.testing.assert_allclose(sliced, full[1:3, 1:2, rows, 1:4, 1:3], rtol=1.0e-14, atol=1.0e-15)


def test_canonical_maxwellian_equilibrium_types_and_validation():
    # Unsupported equilibrium types (e.g. SLAB = 4) fall back to ordinary rho as in GENE-X.
    run_slab_canon, mesh, velocity = _synthetic_run_and_mesh(equilibrium_type=4, use_canonical=True)
    run_slab_ord = replace(
        run_slab_canon,
        initial_condition=replace(run_slab_canon.initial_condition, use_canonical_maxw=False),
    )
    np.testing.assert_array_equal(
        _initial_distribution(run_slab_canon.species, mesh, velocity, run_slab_canon),
        _initial_distribution(run_slab_ord.species, mesh, velocity, run_slab_ord),
    )

    # SALPHA (5) computes global min/max psi_lo/psi_up when attributes are omitted, and preserves RZ parity.
    run_salpha, mesh_salpha, velocity = _synthetic_run_and_mesh(equilibrium_type=5, use_canonical=True)
    mesh_salpha.pop("psi_lo")
    mesh_salpha.pop("psi_up")
    mesh_salpha.pop("psi_norm_fac")
    salpha_full = _initial_distribution(run_salpha.species, mesh_salpha, velocity, run_salpha)
    assert np.all(np.isfinite(salpha_full))
    rows = np.array([0, 2, 4], dtype=np.int64)
    salpha_rz = _initial_distribution(run_salpha.species, mesh_salpha, velocity, run_salpha, mesh_rows=rows)
    np.testing.assert_allclose(salpha_rz, salpha_full[:, :, rows, :, :], rtol=1.0e-14, atol=1.0e-15)

    # Numerical equilibrium missing required flux metadata fails explicitly.
    run_num, mesh_missing, velocity = _synthetic_run_and_mesh(equilibrium_type=3, use_canonical=True)
    mesh_missing["psi"] = None
    with pytest.raises(ValueError, match="magnetic_field/psi"):
        _initial_distribution(run_num.species, mesh_missing, velocity, run_num)

    run_num, mesh_no_attr, velocity = _synthetic_run_and_mesh(equilibrium_type=3, use_canonical=True)
    mesh_no_attr["psi_lo"] = None
    with pytest.raises(ValueError, match="psi_norm_fac, psi_lo, and psi_up"):
        _initial_distribution(run_num.species, mesh_no_attr, velocity, run_num)


def test_canonical_maxwellian_mesh_generation_and_run_workflow(tmp_path: Path):
    r0 = 1.15
    axis_btor = 1.25
    psi_sep = 0.125
    eq_path = tmp_path / "circ_canon.nc"
    with Dataset(eq_path, "w") as ds:
        r = np.linspace(0.3, 2.0, 61)
        z = np.linspace(-1.0, 1.0, 61)
        ds.createDimension("R", r.size)
        ds.createDimension("Z", z.size)
        geom = ds.createGroup("Magnetic_geometry")
        geom.createVariable("R", "f8", ("R",))[:] = r
        geom.createVariable("Z", "f8", ("Z",))[:] = z
        geom.createVariable("psi", "f8", ("Z", "R"))[:] = 0.5 * ((r[None, :] - r0) ** 2 + z[:, None] ** 2)
        geom.setncattr("magnetic_axis_R", r0)
        geom.setncattr("magnetic_axis_Z", 0.0)
        geom.setncattr("axis_Btor", axis_btor)
        geom.setncattr("x_point_R", r0)
        geom.setncattr("x_point_Z", -0.5)
        limits = ds.createGroup("Psi_limits")
        limits.setncattr("psi_axis", 0.0)
        limits.setncattr("psi_separatrix", psi_sep)
        limits.setncattr("rho_min", 0.0)
        limits.setncattr("rho_max", 1.0)
        grid = ds.createGroup("Grid_limits")
        for k, v in {
            "spline_rmin": 0.3,
            "spline_rmax": 2.0,
            "spline_zmin": -1.0,
            "spline_zmax": 1.0,
            "grid_rmin": r0 - 0.5,
            "grid_rmax": r0 + 0.5,
            "grid_zmin": -0.5,
            "grid_zmax": 0.5,
        }.items():
            grid.setncattr(k, v)
        poly = ds.createGroup("divertor_polygon")
        poly.createDimension("points", 5)
        poly.createVariable("R_points", "f8", ("points",))[:] = [3.0, 4.0, 4.0, 3.0, 3.0]
        poly.createVariable("Z_points", "f8", ("points",))[:] = [3.0, 3.0, 4.0, 4.0, 3.0]
        poly.setncattr("invert", 0)

    def write_params(path: Path, *, use_canonical: bool) -> None:
        path.write_text(
            f"""&params_normalization
 L_ref=1.0
 B_ref=1.0
 T_ref=0.05
 n_ref=1.0
/
&params_mesh
 equilibrium_type=3
 spacing_RZ=0.08
 n_points_phi=4
 n_points_vp=8
 n_points_mu=4
 n_points_sp=2
 length_vp=6.0
 length_mu=16.0
 quad_type_vp='simpson'
 grid_type_mu='gauss-laguerre'
 n_levels=1
 int_order=3
/
&equi_numerical_params
 equilibrium_case='circ_canon'
 path_to_netcdf='.'
 flip_Z=.false.
 set_rhomin=.false.
/
&params_species
 masses=2.0,0.05
 charges=1.0,-1.0
 names='ions','electrons'
/
&params_gyrokinetic_system
 with_em_flutter=.true.
 with_bpar=.false.
 with_nlin_polarization=.true.
/
&params_initial_condition
 initial_perturbation='none'
 use_canonical_maxw={".true." if use_canonical else ".false."}
/
&params_time_loop
 dt=1.0e-4
 n_timesteps=1
 steps_diagnostics=1
 steps_checkpoint=1
 time_stepping_scheme='rk4'
 start_from_checkpoint=.false.
/
&params_numerical_scheme
 buf_zone_size=0
 buf_zone_strength=0.0
/
&params_collisions
 coll_type='none'
/
""",
            encoding="utf-8",
        )

    for name in ("ions", "electrons"):
        (tmp_path / f"params_{name}.txt").write_text(
            """&params_species_config
 dist_initial_type='maxw'
 is_isotropic=.true.
 profile_type_dens='sine'
 profile_type_temp='sine'
/
&params_profile_sine_dens
 rho_min=0.2
 rho_max=0.9
 amp_min=0.5
 amp_max=1.5
/
&params_profile_sine_temp
 rho_min=0.2
 rho_max=0.9
 amp_min=0.8
 amp_max=2.0
/
""",
            encoding="utf-8",
        )

    params_canon = tmp_path / "params_in.txt"
    params_ord = tmp_path / "params_ord.txt"
    write_params(params_canon, use_canonical=True)
    write_params(params_ord, use_canonical=False)

    mesh_path = tmp_path / "mesh.nc"
    generate_mesh_nc(
        output_mesh_path=mesh_path,
        equilibrium_path=eq_path,
        params_path=params_canon,
        flip_z=False,
        spline_backend_override="scipy",
        rk4_substeps=4,
    )

    expected_psi_norm = 2.0 * np.pi * r0**2 * axis_btor
    with Dataset(mesh_path) as ds:
        mag = ds.groups["magnetic_field"]
        assert float(mag.getncattr("psi_norm_fac")) == pytest.approx(expected_psi_norm, rel=1.0e-13)
        assert float(mag.getncattr("psi_lo")) == pytest.approx(0.0, abs=1.0e-15)
        assert float(mag.getncattr("psi_up")) == pytest.approx(psi_sep / expected_psi_norm, rel=1.0e-13)
        assert float(mag.getncattr("absB_max")) > 0.0

    art_canon = run_case(
        RunRequest.from_paths(params_canon, mesh=mesh_path, output_dir=tmp_path / "out_canon", field_solver="hypre")
    )
    art_ord = run_case(
        RunRequest.from_paths(params_ord, mesh=mesh_path, output_dir=tmp_path / "out_ord", field_solver="hypre")
    )
    assert dict(art_canon.report.metadata)["all_finite"] is True
    f_canon = np.asarray(art_canon.run_result.state.distribution)
    f_ord = np.asarray(art_ord.run_result.state.distribution)
    assert np.linalg.norm(f_canon - f_ord) / np.linalg.norm(f_ord) > 1.0e-3
