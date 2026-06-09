from __future__ import annotations

from genejax_refactor.field_solver.validation.annulus_mms import AnnulusMMSConfig, run_annulus_mms


def test_gmg_field_solver_annulus_mms_small() -> None:
    report = run_annulus_mms(
        AnnulusMMSConfig(
            n=32,
            levels=3,
            batch_size=2,
            maxiter=80,
        )
    )

    assert report["ok"], report
    assert report["solution_relative_error"] <= report["solution_relative_error_tol"]
    assert report["residual_relative_norm"] <= report["residual_relative_norm_tol"]
