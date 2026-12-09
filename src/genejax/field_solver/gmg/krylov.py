"""Krylov iterations for field solvers."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def bicgstab_batched(matvec, rhs, *, x0, tol: float, atol: float, maxiter: int, preconditioner,
                     dot=None, initialize_collectives=False):
    """Batched BiCGSTAB with per-row convergence."""

    dot = batched_vdot if dot is None else dot

    def norm(value):
        return jnp.sqrt(jnp.maximum(jnp.real(dot(value, value)), 0.0))
    x = x0
    r = rhs - matvec(x)
    r_hat = r
    zeros = jnp.zeros_like(rhs)
    rho = jnp.ones((rhs.shape[0],), dtype=rhs.dtype)
    alpha = jnp.ones((rhs.shape[0],), dtype=rhs.dtype)
    omega = jnp.ones((rhs.shape[0],), dtype=rhs.dtype)
    v = zeros
    p = zeros
    rhs_norm = norm(rhs)
    threshold = jnp.maximum(
        jnp.asarray(float(atol), dtype=rhs.dtype),
        jnp.asarray(float(tol), dtype=rhs.dtype) * rhs_norm,
    )
    residual_norm = norm(r)
    eps = jnp.asarray(1.0e-300, dtype=rhs.dtype)
    counts = jnp.zeros((rhs.shape[0],), dtype=jnp.int32)

    def active_mask(norms, omega_value):
        return (norms > threshold) & (jnp.abs(omega_value) > eps)

    def keep_going(carry):
        iteration, _x, _r, _r_hat, _rho, _alpha, omega_value, _v, _p, norms, _counts = carry
        active = jnp.any(active_mask(norms, omega_value))
        if initialize_collectives:
            # XLA's GPU collective thunks rendezvous across local devices on
            # first use. Every team must enter the body once, even when its
            # initial guess is already converged. The active masks below keep
            # those solutions and their iteration counts exactly unchanged.
            active = active | (iteration == 0)
        return (iteration < int(maxiter)) & active

    def choose(mask, new, old):
        return jnp.where(mask[:, None], new, old)

    def choose_scalar(mask, new, old):
        return jnp.where(mask, new, old)

    def body(carry):
        iteration, x, r, r_hat, rho_old, alpha_old, omega_old, v_old, p_old, residual_norm_old, counts = carry
        active = active_mask(residual_norm_old, omega_old)
        rho_new = dot(r_hat, r)
        beta = safe_divide(rho_new, rho_old, eps) * safe_divide(alpha_old, omega_old, eps)
        p = r + beta[:, None] * (p_old - omega_old[:, None] * v_old)
        p_hat = preconditioner(p)
        v = matvec(p_hat)
        alpha_new = safe_divide(rho_new, dot(r_hat, v), eps)
        s = r - alpha_new[:, None] * v
        s_hat = preconditioner(s)
        t = matvec(s_hat)
        omega_new = safe_divide(dot(t, s), dot(t, t), eps)
        x_next = x + alpha_new[:, None] * p_hat + omega_new[:, None] * s_hat
        r_next = s - omega_new[:, None] * t
        residual_norm = norm(r_next)
        return (
            iteration + 1,
            choose(active, x_next, x),
            choose(active, r_next, r),
            r_hat,
            choose_scalar(active, rho_new, rho_old),
            choose_scalar(active, alpha_new, alpha_old),
            choose_scalar(active, omega_new, omega_old),
            choose(active, v, v_old),
            choose(active, p, p_old),
            choose_scalar(active, residual_norm, residual_norm_old),
            counts + active.astype(jnp.int32),
        )

    initial = (
        jnp.asarray(0, dtype=jnp.int32),
        x,
        r,
        r_hat,
        rho,
        alpha,
        omega,
        v,
        p,
        residual_norm,
        counts,
    )
    final = jax.lax.while_loop(keep_going, body, initial)
    return final[1], final[10]


def safe_divide(numerator, denominator, eps):
    return numerator / jnp.where(jnp.abs(denominator) > eps, denominator, eps)


def batched_vdot(a, b):
    return jnp.sum(jnp.conj(a) * b, axis=1)


def batched_norm(values):
    return jnp.sqrt(jnp.maximum(jnp.real(batched_vdot(values, values)), 0.0))
