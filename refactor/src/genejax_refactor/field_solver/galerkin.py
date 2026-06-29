"""Shared residual-deflation helpers for field Galerkin reconstruction."""

from __future__ import annotations

import jax.numpy as jnp

from genejax_refactor.field_solver.operators import field_matvec_batched


_RELATIVE_RESIDUAL_BATCH_FLOOR = 1.0e-12


def field_residual_info(coeffs, rhs, x, field_static):
    """Return max residual norm, relative residual, and operator-action norm."""

    ax = field_matvec_batched(coeffs, x, field_static)
    residual = rhs - ax
    inner0 = field_static.field_solver_arrays["inner0"]
    residual_inner = residual[:, inner0]
    rhs_inner = rhs[:, inner0]
    ax_inner = ax[:, inner0]
    residual_norm = jnp.linalg.norm(residual_inner.reshape((residual_inner.shape[0], -1)), axis=1)
    rhs_norm = jnp.linalg.norm(rhs_inner.reshape((rhs_inner.shape[0], -1)), axis=1)
    ax_norm = jnp.linalg.norm(ax_inner.reshape((ax_inner.shape[0], -1)), axis=1)
    batch_scale = jnp.maximum(jnp.max(rhs_norm), jnp.max(ax_norm))
    scale_floor = _RELATIVE_RESIDUAL_BATCH_FLOOR * jnp.maximum(
        batch_scale,
        jnp.asarray(1.0, dtype=jnp.float64),
    )
    relative_scale = jnp.maximum(jnp.maximum(rhs_norm, ax_norm), scale_floor)
    relative = residual_norm / relative_scale
    return jnp.max(residual_norm), jnp.max(relative), jnp.max(ax_norm)


def residual_deflation_candidate(coeffs, rhs, x0, basis, field_static):
    """Apply a small residual-deflation solve in the supplied field basis."""

    rank = int(basis.shape[-1])
    if rank == 0:
        return x0
    actions = tuple(
        field_matvec_batched(coeffs, basis[..., column], field_static)
        for column in range(rank)
    )
    w = jnp.stack(actions, axis=-1)
    residual = rhs - field_matvec_batched(coeffs, x0, field_static)
    inner0 = field_static.field_solver_arrays["inner0"]
    w_inner = w[:, inner0, :]
    residual_inner = residual[:, inner0]
    gram = jnp.einsum("bir,bis->brs", w_inner, w_inner)
    rhs_small = jnp.einsum("bir,bi->br", w_inner, residual_inner)
    eye = jnp.eye(rank, dtype=jnp.float64)[None, :, :]
    scale = jnp.maximum(
        jnp.mean(jnp.diagonal(gram, axis1=1, axis2=2), axis=1),
        jnp.asarray(1.0, dtype=jnp.float64),
    )
    coeff = jnp.linalg.solve(
        gram + (1.0e-14 * scale)[:, None, None] * eye,
        rhs_small[..., None],
    )[..., 0]
    correction = jnp.einsum("bnr,br->bn", basis, coeff)
    return x0 + correction


def galerkin_residual_candidate(coeffs, rhs, guess, basis, field_static):
    """Return a residual-deflated candidate and residual gate diagnostics."""

    candidate = residual_deflation_candidate(coeffs, rhs, guess, basis, field_static)
    candidate_residual, candidate_relative, candidate_ax_norm = field_residual_info(
        coeffs,
        rhs,
        candidate,
        field_static,
    )
    initial_residual, initial_relative, initial_ax_norm = field_residual_info(
        coeffs,
        rhs,
        guess,
        field_static,
    )
    return (
        candidate,
        candidate_residual,
        candidate_relative,
        initial_relative,
        initial_residual,
        initial_ax_norm,
        candidate_ax_norm,
    )


__all__ = [
    "field_residual_info",
    "galerkin_residual_candidate",
    "residual_deflation_candidate",
]
