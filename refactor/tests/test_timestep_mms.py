from __future__ import annotations

from genejax_refactor.validation.timestep_mms import TimestepMMSConfig, run_timestep_mms


def test_timestep_mms_rk4_schemes_converge_at_fourth_order() -> None:
    report = run_timestep_mms(
        TimestepMMSConfig(
            step_counts=(4, 8, 16, 32),
            schemes=("rk4", "rk4-3/8"),
            min_observed_order=3.75,
            final_error_tol=1.0e-7,
        )
    )

    assert report["ok"], report
    assert [scheme["scheme"] for scheme in report["schemes"]] == ["rk4", "rk4-3/8"]
    for scheme in report["schemes"]:
        assert scheme["final_error"] <= report["final_error_tol"]
        assert scheme["observed_order"] >= report["min_observed_order"]
