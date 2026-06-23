from __future__ import annotations

import pytest

from genejax_refactor.timestep.field_tolerance import estimate_field_tolerance_from_rhs


def test_field_tolerance_estimate_uses_fourth_order_rhs_budget() -> None:
    import jax.numpy as jnp

    current = jnp.asarray([2.0, 0.0], dtype=jnp.float64)
    previous = jnp.asarray([1.0, 0.0], dtype=jnp.float64)

    estimate = estimate_field_tolerance_from_rhs(
        current,
        previous,
        stage_index=2,
        dt=0.25,
        safety=0.1,
        rho_floor=1.0e-6,
        rho_cap=1.0,
    )

    assert estimate["available"] is True
    assert estimate["stage_index"] == 2
    assert estimate["rho_raw"] == pytest.approx(0.5)
    assert estimate["rho_used"] == pytest.approx(0.5)
    assert estimate["target_rhs_defect_rel"] == pytest.approx(0.1 * 0.5**4)
    assert estimate["estimated_field_tol"] == pytest.approx(0.1 * 0.5**4)


def test_first_stage_field_tolerance_estimate_is_marked_unavailable() -> None:
    import jax.numpy as jnp

    estimate = estimate_field_tolerance_from_rhs(
        jnp.ones((2,), dtype=jnp.float64),
        None,
        stage_index=1,
        dt=0.25,
    )

    assert estimate["available"] is False
    assert estimate["reason"] == "first_stage_no_previous_rhs"
    assert estimate["estimated_field_tol"] is None
