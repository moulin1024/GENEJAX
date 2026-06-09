"""Quadrature contracts for reusable moment calculations."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp


@dataclass(frozen=True)
class QuadratureSpec:
    """Named quadrature axes and weights."""

    axes: tuple[str, ...]
    weight_names: tuple[str, ...]


def velocity_area_weights(vp_weights, mu_weights):
    """Return ``pi * w_vp * w_mu`` velocity-area weights."""

    return jnp.pi * vp_weights[:, None] * mu_weights[None, :]


def field_moment_weights(vp, mu, vp_weights, mu_weights):
    """Velocity quadrature weights for ``1, vp, vp^2, mu, vp*mu``."""

    velocity_weight = velocity_area_weights(vp_weights, mu_weights)
    return jnp.stack(
        [
            velocity_weight,
            vp[:, None] * velocity_weight,
            (vp * vp)[:, None] * velocity_weight,
            mu[None, :] * velocity_weight,
            vp[:, None] * mu[None, :] * velocity_weight,
        ],
        axis=0,
    )


def field_velocity_moments(distribution, vp, mu, vp_weights, mu_weights):
    """Return the five velocity moments used by Maxwell field inputs."""

    weights = field_moment_weights(vp, mu, vp_weights, mu_weights)
    if distribution.ndim == 6:
        return jnp.einsum("psijvl,kvl->psijk", distribution, weights, optimize=True)
    if distribution.ndim == 5:
        return jnp.einsum("psmvl,kvl->psmk", distribution, weights, optimize=True)
    raise ValueError(f"unsupported distribution rank: {distribution.ndim}")
