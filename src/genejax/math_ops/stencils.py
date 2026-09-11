"""Finite-difference stencil contracts.

Implementation intentionally remains minimal in this skeleton phase.  Existing
field-solver-local stencil helpers should migrate here only after their tests
define backend-neutral behavior.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp

CENTERED_4TH_OFFSETS = (
    (2, -1.0 / 12.0),
    (1, 2.0 / 3.0),
    (-1, -2.0 / 3.0),
    (-2, 1.0 / 12.0),
)


def vp_shift_slices(offset: int) -> tuple[slice, slice]:
    """Return target/source slices for a centered ``vp`` stencil offset."""

    if offset == 0:
        return slice(None), slice(None)
    if offset == 2:
        return slice(None, -2), slice(2, None)
    if offset == 1:
        return slice(None, -1), slice(1, None)
    if offset == -1:
        return slice(1, None), slice(None, -1)
    if offset == -2:
        return slice(2, None), slice(None, -2)
    raise ValueError(f"unsupported vp offset {offset}")


@dataclass(frozen=True)
class StencilSpec:
    """Backend-neutral finite-difference stencil metadata."""

    axis: str
    order: int
    boundary: str


def centered_vp_derivative_4th(values, vp):
    """Fourth-order centered derivative along the ``vp`` axis with zero ghosts."""

    zero1 = jnp.zeros_like(values[..., :1, :])
    zero2 = jnp.zeros_like(values[..., :2, :])
    right1 = jnp.concatenate((values[..., 1:, :], zero1), axis=-2)
    right2 = jnp.concatenate((values[..., 2:, :], zero2), axis=-2)
    left1 = jnp.concatenate((zero1, values[..., :-1, :]), axis=-2)
    left2 = jnp.concatenate((zero2, values[..., :-2, :]), axis=-2)
    return (-right2 / 12.0 + 2.0 * right1 / 3.0 - 2.0 * left1 / 3.0 + left2 / 12.0) / (vp[1] - vp[0])


def vp_shift_with_halos(values, halos, offset):
    """Read a shifted owned velocity tile using two boundary cells per side."""
    if offset == 0:
        return values
    if offset not in (-2, -1, 1, 2):
        raise ValueError(f"unsupported vp offset {offset}")
    lower, upper = halos
    if offset > 0:
        return jnp.concatenate((values[..., offset:, :], upper[..., :offset, :]), axis=-2)
    return jnp.concatenate((lower[..., offset:, :], values[..., :offset, :]), axis=-2)


def shifted_vp_derivative_reduction(values, vp, reducer):
    """Apply a centered ``vp`` derivative while reducing each shifted source."""

    inv_dv = 1.0 / (vp[1] - vp[0])
    out = None
    for offset, coefficient in CENTERED_4TH_OFFSETS:
        target_v, source_v = vp_shift_slices(offset)
        term = coefficient * inv_dv * reducer(target_v, values[..., source_v, :])
        out = term if out is None else out + term
    return out


def centered_periodic_derivative_4th(values, spacing, *, axis: int):
    """Fourth-order centered derivative on a periodic axis."""

    step = _uniform_spacing_value(spacing, dtype=values.dtype)
    derivative = jnp.zeros_like(values)
    for offset, weight in CENTERED_4TH_OFFSETS:
        derivative = derivative + weight * jnp.roll(values, shift=-offset, axis=axis)
    return derivative / step


def _uniform_spacing_value(spacing, *, dtype):
    spacing_array = jnp.asarray(spacing, dtype=dtype)
    if spacing_array.ndim == 0:
        return spacing_array
    return spacing_array[1] - spacing_array[0]
