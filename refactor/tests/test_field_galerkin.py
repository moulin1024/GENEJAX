from __future__ import annotations

from types import SimpleNamespace

import jax.numpy as jnp

from genejax_refactor.field_solver import galerkin


def _field_static():
    return SimpleNamespace(field_solver_arrays={"inner0": jnp.array([0, 1])})


def test_field_residual_info_uses_batch_scale_floor_for_near_zero_rhs(monkeypatch) -> None:
    rhs = jnp.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    ax = rhs.at[0, 0].set(-1.0e-14)

    def matvec(_coeffs, _x, _field_static):
        return ax

    monkeypatch.setattr(galerkin, "field_matvec_batched", matvec)

    residual, relative, ax_norm = galerkin.field_residual_info(None, rhs, None, _field_static())

    assert jnp.allclose(residual, 1.0e-14)
    assert jnp.allclose(ax_norm, 10.0)
    assert relative < 1.0e-2


def test_field_residual_info_still_rejects_resolved_near_zero_residual(monkeypatch) -> None:
    rhs = jnp.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
        ],
        dtype=jnp.float64,
    )
    ax = rhs.at[0, 0].set(-1.0e-2)

    def matvec(_coeffs, _x, _field_static):
        return ax

    monkeypatch.setattr(galerkin, "field_matvec_batched", matvec)

    _residual, relative, _ax_norm = galerkin.field_residual_info(None, rhs, None, _field_static())

    assert relative > 1.0e-2
