from __future__ import annotations

import math
from pathlib import Path

import pytest

from genejax_refactor.validation.genex_mms import (
    GenexSlabFieldMMSConfig,
    GenexSlabFullWorkflowMMSConfig,
    GenexSlabMMSConfig,
    build_slab_grid,
    run_genex_slab_full_workflow_mms,
    run_genex_slab_field_mms,
    run_genex_slab_mms,
)


GENEX_MMS_ROOT = Path(__file__).resolve().parents[2] / "audit" / "genex" / "src" / "mms"


def test_genex_slab_grid_phi_shift_avoids_symmetry_zero_planes() -> None:
    grid = build_slab_grid(GenexSlabMMSConfig(n_r=2, n_z=2, n_phi=4, n_vp=2, n_mu=1))

    assert min(abs(math.cos(float(phi))) for phi in grid.phi) > 1.0e-12


@pytest.mark.skipif(not GENEX_MMS_ROOT.exists(), reason="GENEX MMS formula files are not available")
def test_genex_slab_mms_rk4_and_galerkin_check() -> None:
    report = run_genex_slab_mms(
        GenexSlabMMSConfig(
            formula_root=GENEX_MMS_ROOT,
            n_r=3,
            n_z=3,
            n_phi=4,
            n_vp=4,
            n_mu=3,
            step_counts=(8, 16, 32),
            final_error_tol=1.0e-5,
            min_observed_order=3.5,
        )
    )

    assert report["ok"], report
    assert report["formula_consistency"]["ok"], report["formula_consistency"]
    assert [scheme["scheme"] for scheme in report["schemes"]] == ["rk4", "rk4_galerkin"]
    for scheme in report["schemes"]:
        assert scheme["final_error"] <= 1.0e-5
        assert scheme["observed_order"] >= 3.5
    galerkin = report["schemes"][1]["field_galerkin"]
    assert galerkin["total"] > 0


@pytest.mark.skipif(not GENEX_MMS_ROOT.exists(), reason="GENEX MMS formula files are not available")
def test_genex_slab_field_mms_uses_real_field_solver() -> None:
    report = run_genex_slab_field_mms(
        GenexSlabFieldMMSConfig(
            formula_root=GENEX_MMS_ROOT,
            n_values=(8, 16),
            n_phi=2,
            solver="direct",
            solution_error_tol=2.0e-2,
            min_observed_order=1.5,
        )
    )

    assert report["ok"], report
    assert report["schema"] == "genejax_refactor.validation.genex_slab_field_mms.v1"
    assert report["final_error"] > 1.0e-4
    assert report["observed_order"] >= 1.5
    assert report["reports"][-1]["phi"]["relative_l2_inner"] < report["reports"][0]["phi"]["relative_l2_inner"]
    assert report["reports"][-1]["apar"]["relative_l2_inner"] < report["reports"][0]["apar"]["relative_l2_inner"]


@pytest.mark.skipif(not GENEX_MMS_ROOT.exists(), reason="GENEX MMS formula files are not available")
def test_genex_slab_full_workflow_mms_rk4_source_path() -> None:
    report = run_genex_slab_full_workflow_mms(
        GenexSlabFullWorkflowMMSConfig(
            formula_root=GENEX_MMS_ROOT,
            n_r=3,
            n_z=3,
            n_phi=4,
            n_vp=5,
            n_mu=2,
            step_counts=(4, 8, 16),
            field_solver="direct",
            time_schemes=("rk4", "rk4_galerkin"),
            final_error_tol=1.0e-4,
            min_observed_order=3.0,
        )
    )

    assert report["ok"], report
    assert report["schema"] == "genejax_refactor.validation.genex_slab_full_workflow_mms.v1"
    assert report["time_scheme"] == "rk4"
    assert report["time_schemes"] == ["rk4", "rk4_galerkin"]
    assert report["ohm_enabled"] is True
    assert report["induction_enabled"] is True
    assert report["final_error"] <= 1.0e-4
    assert report["observed_order"] >= 3.0
    assert report["errors"][-1] < report["errors"][0]
    galerkin = report["schemes"][1]
    assert galerkin["scheme"] == "rk4_galerkin"
    assert galerkin["final_error"] <= 1.0e-4
    assert galerkin["observed_order"] >= 3.0
    assert galerkin["reports"][-1]["field_galerkin"]["acceptance_rate"] > 0.0
