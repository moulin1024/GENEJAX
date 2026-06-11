from __future__ import annotations

import pytest

from genejax_refactor.field_solver.validation.annulus_mms import AnnulusMMSConfig, run_annulus_mms


@pytest.mark.parametrize("levels", [2, 3])
def test_gmg_field_solver_annulus_mms_small(levels: int) -> None:
    report = run_annulus_mms(
        AnnulusMMSConfig(
            n=32,
            levels=levels,
            batch_size=2,
            maxiter=80,
        )
    )

    assert report["ok"], report
    assert report["policy"]["krylov"] == "bicgstab"
    assert report["policy"]["smoother"] == "weighted_jacobi"
    assert report["solution_relative_error"] <= report["solution_relative_error_tol"]
    assert report["residual_relative_norm"] <= report["residual_relative_norm_tol"]


def test_tight_gmg_recovers_mms_direct_reference() -> None:
    report = run_annulus_mms(
        AnnulusMMSConfig(
            n=24,
            levels=2,
            batch_size=1,
            rtol=1.0e-10,
            atol=1.0e-13,
            maxiter=120,
            presweeps=5,
            postsweeps=5,
            coarse_sweeps=30,
        )
    )

    assert report["ok"], report
    assert report["solution_relative_error"] <= 1.0e-7
    assert report["residual_relative_norm"] <= 5.0e-10
