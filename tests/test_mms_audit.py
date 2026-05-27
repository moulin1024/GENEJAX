from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for import_root in (ROOT, ROOT / "legacy"):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from refactor.runtime.audit.mms import (
    MMS_COLUMNS,
    MMSParameters,
    grid_mms_params,
    mms_rows_close,
    read_mms_table,
    relative_error,
    single_process_grid_mms_cases,
    slab_mms_solution_distribution,
    slab_mms_solution_fields,
)


GENEX_MMS_REFERENCE_ROOT = ROOT / "audit/genex-public/cicd/mms-testing/references"


def test_single_process_grid_mms_cases_follow_genex_config(request: pytest.FixtureRequest) -> None:
    cases = single_process_grid_mms_cases(GENEX_MMS_REFERENCE_ROOT)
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
    for case in single_process_grid_mms_cases(GENEX_MMS_REFERENCE_ROOT):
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


def _require_genex_mms_references() -> None:
    if not GENEX_MMS_REFERENCE_ROOT.exists():
        pytest.skip(f"GENEX MMS references are not available: {GENEX_MMS_REFERENCE_ROOT}")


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
