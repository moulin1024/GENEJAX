from __future__ import annotations

import jax.numpy as jnp

from genejax_refactor.timestep.sectioned_runner import _galerkin_candidate_accepted


def test_galerkin_gate_accepts_roundoff_residual_without_strict_improvement() -> None:
    accepted = _galerkin_candidate_accepted(
        jnp.asarray(1.0e-16, dtype=jnp.float64),
        jnp.asarray(1.0e-17, dtype=jnp.float64),
        1.0e-1,
    )

    assert bool(accepted)


def test_galerkin_gate_rejects_non_improving_residual_above_roundoff_floor() -> None:
    accepted = _galerkin_candidate_accepted(
        jnp.asarray(1.0e-8, dtype=jnp.float64),
        jnp.asarray(1.0e-9, dtype=jnp.float64),
        1.0e-1,
    )

    assert not bool(accepted)
