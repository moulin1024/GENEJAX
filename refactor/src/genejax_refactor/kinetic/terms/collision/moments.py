"""Collision velocity-space moment helpers."""

from __future__ import annotations

from genejax_refactor.math_ops.quadrature import field_velocity_moments


def collision_velocity_moments(distribution, vp, mu, vp_weights, mu_weights):
    """Return velocity moments used by collision model builders."""

    return field_velocity_moments(distribution, vp, mu, vp_weights, mu_weights)
