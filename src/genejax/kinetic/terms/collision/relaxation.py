"""Collision relaxation subterms."""

from __future__ import annotations


def collision_relaxation_rhs(distribution, target, frequency):
    """Return the relaxation collision RHS ``frequency * (target - distribution)``."""

    return frequency * (target - distribution)
