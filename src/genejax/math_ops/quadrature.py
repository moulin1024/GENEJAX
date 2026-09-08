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

    weights = vp_weights[:, None] * mu_weights[None, :]
    return jnp.pi * weights


def field_moment_weights(vp, mu, vp_weights, mu_weights):
    """Velocity quadrature weights for ``1, vp, vp^2, mu, vp*mu``."""

    velocity_weight = velocity_area_weights(vp_weights, mu_weights)
    vp_axis = vp[:, None]
    mu_axis = mu[None, :]
    return jnp.stack(
        [
            velocity_weight * _integer_power(vp_axis, 0) * _integer_power(mu_axis, 0),
            velocity_weight * _integer_power(vp_axis, 1) * _integer_power(mu_axis, 0),
            velocity_weight * _integer_power(vp_axis, 2) * _integer_power(mu_axis, 0),
            velocity_weight * _integer_power(vp_axis, 0) * _integer_power(mu_axis, 1),
            velocity_weight * _integer_power(vp_axis, 1) * _integer_power(mu_axis, 1),
        ],
        axis=0,
    )


def _integer_power(values, power: int):
    if int(power) == 0:
        return jnp.ones_like(values)
    result = values
    for _ in range(1, int(power)):
        result = result * values
    return result


def field_velocity_moments(distribution, vp, mu, vp_weights, mu_weights):
    """Return the five velocity moments used by Maxwell field inputs."""

    weights = field_moment_weights(vp, mu, vp_weights, mu_weights)
    if distribution.ndim == 6:
        return jnp.einsum("psijvl,kvl->psijk", distribution, weights, optimize=True)
    if distribution.ndim == 5:
        return jnp.einsum("psmvl,kvl->psmk", distribution, weights, optimize=True)
    raise ValueError(f"unsupported distribution rank: {distribution.ndim}")
