from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

ROOT = Path(__file__).resolve().parents[1]
for import_root in (ROOT, ROOT / "legacy"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from refactor.runtime.audit.mms import (
    MMS_COLUMNS,
    MMSParameters,
    eval_genex_mms_solution,
    eval_genex_mms_sources,
    genex_mms_effective_spacing_rz,
    genex_mms_error_report,
    genex_mms_exact_arrays,
    grid_mms_params,
    mms_parameters_for_case,
    mms_rows_close,
    read_mms_table,
    relative_error,
    slab_mms_solution_distribution,
    slab_mms_solution_fields,
)
from audit.mms.setup import (
    GENEX_MMS_REFERENCE_ROOT,
    GENEX_MMS_SOURCE_ROOT,
    grid_mms_cases,
    single_process_grid_mms_cases,
)
from refactor.execution.jax.mms import (
    add_maxwell_sources,
    add_ohm_source,
    add_vlasov_sources,
    apply_exact_distribution_boundaries,
    exact_boundary_rhs,
    exact_distribution,
    exact_fields,
)
from refactor.execution.jax.types import JaxFieldInputs


def test_grid_mms_setup_lists_complete_in_scope_suite() -> None:
    cases = grid_mms_cases()
    assert len(cases) == 16
    assert [case.case_id for case in cases[:4]] == [
        "grid/slab/resolution_1",
        "grid/slab/resolution_2",
        "grid/slab/resolution_3",
        "grid/slab/resolution_4",
    ]
    assert [case.case_id for case in cases[-4:]] == [
        "grid/dommaschk/resolution_1",
        "grid/dommaschk/resolution_2",
        "grid/dommaschk/resolution_3",
        "grid/dommaschk/resolution_4",
    ]


def test_single_process_grid_mms_cases_follow_genex_config(request: pytest.FixtureRequest) -> None:
    cases = single_process_grid_mms_cases()
    assert [case.case_id for case in cases] == [
        "grid/slab/resolution_1",
        "grid/slab/resolution_2",
        "grid/circular/resolution_1",
        "grid/salpha/resolution_1",
    ]
    assert all(case.n_procs == 1 for case in cases)

    slab_1 = cases[0].params
    assert slab_1["params_mesh"]["equilibrium_type"] == 4
    assert slab_1["params_mesh"]["n_points_phi"] == 16
    assert slab_1["params_mesh"]["n_points_vp"] == 16
    assert slab_1["params_mesh"]["n_points_mu"] == 4
    assert slab_1["params_mesh"]["n_levels"] == 1
    assert slab_1["params_time_loop"]["run_mms"] is True
    assert slab_1["params_gyrokinetic_system"]["with_em_flutter"] is True
    assert slab_1["params_gyrokinetic_system"]["with_nlin_polarization"] is True
    assert slab_1["params_time_loop"]["dt"] == 0.0125
    assert slab_1["params_time_loop"]["n_timesteps"] == 50

    slab_2 = cases[1].params
    assert slab_2["params_mesh"]["n_points_phi"] == 32
    assert slab_2["params_mesh"]["n_points_vp"] == 32
    assert slab_2["params_mesh"]["n_points_mu"] == 8
    assert slab_2["params_mesh"]["n_levels"] == 2
    assert slab_2["params_time_loop"]["dt"] == 0.00625
    assert slab_2["params_time_loop"]["n_timesteps"] == 100

    _emit_mms_summary(
        request,
        "single-rank GENEX MMS cases",
        [f"{case.case_id}: n_procs={case.n_procs}" for case in cases],
    )


def test_genex_mms_reference_tables_are_readable(request: pytest.FixtureRequest) -> None:
    _require_genex_mms_references()
    lines: list[str] = []
    for case in single_process_grid_mms_cases():
        assert case.reference_path is not None
        table = read_mms_table(case.reference_path)
        assert table.shape == (3, len(MMS_COLUMNS))
        assert np.allclose(table[:, 0], [0.0, 0.3125, 0.625])
        comparison = mms_rows_close(table[-1], table[-1])
        assert comparison["allclose"], comparison
        lines.append(_format_final_row(case.case_id, table[-1]))
    _emit_mms_summary(request, "GENEX MMS reference rows", lines)


def test_grid_mms_params_exclude_dommaschk_from_single_process_set() -> None:
    dommaschk = grid_mms_params("dommaschk", 1)
    assert dommaschk["params_parallelization"]["n_procs_phi"] == 2
    assert "dommaschk" not in {case.geometry for case in single_process_grid_mms_cases()}


def test_slab_mms_spacing_matches_genex_power_of_two_mesh_adaptation() -> None:
    slab_1 = grid_mms_params("slab", 1)
    slab_2 = grid_mms_params("slab", 2)

    assert slab_1["params_mesh"]["spacing_RZ"] == 0.0368
    assert genex_mms_effective_spacing_rz(slab_1) == 1.0 / 32.0
    assert genex_mms_effective_spacing_rz(slab_2) == 1.0 / 64.0

    circular_1 = grid_mms_params("circular", 1)
    assert genex_mms_effective_spacing_rz(circular_1) == circular_1["params_mesh"]["spacing_RZ"]


def test_slab_mms_exact_solution_and_relative_error() -> None:
    params = MMSParameters(rho_min=0.0, rho_max=1.0)
    r = np.array([0.25, 0.5, 0.75])
    z = np.array([0.125, 0.25, 0.375])
    phi = np.array([0.0, 0.5, 1.0])
    t = 0.625

    fields = slab_mms_solution_fields(r, z, phi, t, params)
    assert set(fields) == {"phi", "apar", "bpar", "epar"}
    assert np.allclose(fields["apar"], fields["phi"])
    assert np.allclose(fields["bpar"], 0.1 * fields["phi"])

    distribution = slab_mms_solution_distribution(r, z, phi, vp=0.0, mu=0.0, t=t, params=params)
    assert distribution.shape == r.shape
    assert np.all(distribution > 0.0)

    exact_error = relative_error(fields["phi"], fields["phi"])
    assert exact_error.l2 == 0.0
    assert exact_error.linf == 0.0


def test_genex_mms_generated_slab_formulas_match_manual_helpers() -> None:
    params = MMSParameters(rho_min=0.0, rho_max=1.0)
    variables = _mms_variables(params, R=0.25, Z=0.375, phi=0.5, vp=-0.2, mu=0.7, t=0.625)

    manual_fields = slab_mms_solution_fields(
        variables["R"],
        variables["Z"],
        variables["phi"],
        variables["t"],
        params,
    )
    assert np.allclose(eval_genex_mms_solution("slab", "phi", variables), manual_fields["phi"])
    assert np.allclose(eval_genex_mms_solution("slab", "apar", variables), manual_fields["apar"])
    assert np.allclose(eval_genex_mms_solution("slab", "bpar", variables), manual_fields["bpar"])
    assert np.allclose(eval_genex_mms_solution("slab", "epar", variables), manual_fields["epar"])

    manual_distribution = slab_mms_solution_distribution(
        variables["R"],
        variables["Z"],
        variables["phi"],
        variables["vp"],
        variables["mu"],
        variables["t"],
        params,
    )
    assert np.allclose(eval_genex_mms_solution("slab", "ions", variables), manual_distribution)
    assert np.allclose(eval_genex_mms_solution("slab", "electrons", variables), manual_distribution)


def test_genex_mms_generated_sources_are_finite_for_single_process_geometries() -> None:
    _require_genex_mms_sources()
    for case in single_process_grid_mms_cases():
        params = mms_parameters_for_case(case)
        variables = _mms_variables(params, R=0.25, Z=0.375, phi=0.5, vp=-0.2, mu=0.7, t=0.625)
        sources = eval_genex_mms_sources(case.geometry, variables)
        assert set(sources) == {"ions", "electrons", "phi", "apar", "bpar", "epar"}
        for name, value in sources.items():
            assert np.isfinite(value), f"{case.case_id}/{name}"


def test_genex_mms_exact_arrays_and_error_report_use_genejax_layout() -> None:
    params = MMSParameters(rho_min=0.0, rho_max=1.0)
    exact = genex_mms_exact_arrays(
        "slab",
        r=np.array([0.25, 0.5, 0.75]),
        z=np.array([0.125, 0.25, 0.375]),
        phi=np.array([0.0, np.pi / 2]),
        vp=np.array([-0.2, 0.2]),
        mu=np.array([0.1, 0.7]),
        t=0.625,
        params=params,
    )
    assert exact["f"].shape == (2, 2, 3, 2, 2)
    assert exact["phi"].shape == (2, 3)
    assert exact["apar"].shape == (2, 3)
    assert exact["bpar"].shape == (2, 3)
    assert exact["epar"].shape == (2, 3)

    report = genex_mms_error_report(exact, exact)
    assert all(stats.l2 == 0.0 and stats.linf == 0.0 for stats in report.values())


def test_jax_mms_hot_path_helpers_match_genejax_layout() -> None:
    static = _small_jax_mms_static()
    t = jnp.asarray(0.125, dtype=jnp.float64)
    exact_f = exact_distribution(static, t)
    fields = exact_fields(static, t)
    assert exact_f.shape == (2, 2, 3, 2, 2)
    assert fields["phi"].shape == (2, 3)
    assert fields["epar"].shape == (2, 3)

    boundary_f = apply_exact_distribution_boundaries(jnp.zeros_like(exact_f), static, t)
    assert np.allclose(np.asarray(boundary_f[:, :, 0]), np.asarray(exact_f[:, :, 0]))
    assert np.allclose(np.asarray(boundary_f[:, :, 1]), np.asarray(exact_f[:, :, 1]))
    assert np.allclose(np.asarray(boundary_f[:, :, 2]), 0.0)

    rhs = jnp.zeros_like(exact_f)
    sourced_rhs = add_vlasov_sources(rhs, static, t)
    assert sourced_rhs.shape == rhs.shape
    assert np.all(np.isfinite(np.asarray(sourced_rhs)))

    inputs = JaxFieldInputs(
        co_qn=jnp.ones((2, 3), dtype=jnp.float64),
        b_qn=jnp.zeros((2, 3), dtype=jnp.float64),
        b_amps_law=jnp.zeros((2, 3), dtype=jnp.float64),
        b_bpar=jnp.zeros((2, 3), dtype=jnp.float64),
    )
    sourced_inputs = add_maxwell_sources(inputs, static, t)
    target_index = 1
    assert np.allclose(np.asarray(sourced_inputs.b_qn[:, target_index]), np.asarray(fields["phi"][:, target_index]))
    assert np.allclose(np.asarray(sourced_inputs.b_amps_law[:, target_index]), np.asarray(fields["apar"][:, target_index]))

    b_ohm = jnp.zeros((2, 3), dtype=jnp.float64)
    sourced_ohm = add_ohm_source(b_ohm, static, t)
    assert np.allclose(np.asarray(sourced_ohm[:, target_index]), np.asarray(fields["epar"][:, target_index]))
    assert exact_boundary_rhs(static, t, "phi").shape == (2, 1)


def _require_genex_mms_references() -> None:
    if not GENEX_MMS_REFERENCE_ROOT.exists():
        pytest.skip(f"GENEX MMS references are not available: {GENEX_MMS_REFERENCE_ROOT}")


def _require_genex_mms_sources() -> None:
    if not GENEX_MMS_SOURCE_ROOT.exists():
        pytest.skip(f"GENEX MMS generated source files are not available: {GENEX_MMS_SOURCE_ROOT}")


def _mms_variables(params: MMSParameters, *, R: float, Z: float, phi: float, vp: float, mu: float, t: float) -> dict[str, float]:
    return {
        "R": float(R),
        "Z": float(Z),
        "phi": float(phi),
        "vp": float(vp),
        "mu": float(mu),
        "t": float(t),
        "omega": float(params.omega),
        "npol": int(params.npol),
        "ntor": int(params.ntor),
        "nrad": int(params.nrad),
        "q": float(params.q),
        "minorr": float(params.minor_r),
        "shear": float(params.shear),
        "ellax1": float(params.ell_ax1),
        "ellax2": float(params.ell_ax2),
        "rhomin": float(params.rho_min),
        "rhomax": float(params.rho_max),
        "Lref": 1.0,
        "rhoref": 1.0,
        "betaref": 1.0,
    }


def _small_jax_mms_static() -> SimpleNamespace:
    params = MMSParameters(rho_min=0.0, rho_max=1.0)
    return SimpleNamespace(
        species_names=("ions", "electrons"),
        field_solver_arrays={"boundary0": jnp.asarray([2], dtype=jnp.int32)},
        mms_arrays={
            "geometry": "slab",
            "r": jnp.asarray([0.25, 0.5, 0.75], dtype=jnp.float64),
            "z": jnp.asarray([0.125, 0.25, 0.375], dtype=jnp.float64),
            "phi": jnp.asarray([0.0, np.pi / 2.0], dtype=jnp.float64),
            "vp": jnp.asarray([-0.2, 0.2], dtype=jnp.float64),
            "mu": jnp.asarray([0.1, 0.7], dtype=jnp.float64),
            "is_compute": jnp.asarray([1.0, 0.0, 1.0], dtype=jnp.float64),
            "not_ghost": jnp.asarray([0.0, 1.0, 1.0], dtype=jnp.float64),
            "not_in_target": jnp.asarray([1.0, 0.0, 1.0], dtype=jnp.float64),
            "params": {
                "omega": params.omega,
                "npol": params.npol,
                "ntor": params.ntor,
                "nrad": params.nrad,
                "q": params.q,
                "minor_r": params.minor_r,
                "shear": params.shear,
                "ell_ax1": params.ell_ax1,
                "ell_ax2": params.ell_ax2,
                "rho_min": params.rho_min,
                "rho_max": params.rho_max,
            },
            "Lref": 1.0,
            "rhoref": 1.0,
            "betaref": 1.0,
        },
    )


def _format_final_row(case_id: str, row: np.ndarray) -> str:
    values = dict(zip(MMS_COLUMNS, row, strict=True))
    return (
        f"{case_id}: t={values['t']:.4f}, "
        f"L2(ions/electrons/phi)=({values['l2_ions']:.3e}, "
        f"{values['l2_electrons']:.3e}, {values['l2_es_pot']:.3e}), "
        f"Linf(ions/electrons/phi)=({values['linf_ions']:.3e}, "
        f"{values['linf_electrons']:.3e}, {values['linf_es_pot']:.3e})"
    )


def _emit_mms_summary(request: pytest.FixtureRequest, title: str, lines: list[str]) -> None:
    summaries = getattr(request.config, "_genejax_audit_summaries", None)
    if summaries is not None:
        summaries.append((title, lines))
