"""Parallel-velocity finite-difference primitives."""

from __future__ import annotations

import jax.numpy as jnp

CENTERED_4TH_OFFSETS = (
    (2, -1.0 / 12.0),
    (1, 2.0 / 3.0),
    (-1, -2.0 / 3.0),
    (-2, 1.0 / 12.0),
)
HYPERDIFFUSION_4TH_OFFSETS = (
    (-2, 1.0),
    (-1, -4.0),
    (0, 6.0),
    (1, -4.0),
    (2, 1.0),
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


def vp_neighbor_arrays(f):
    """Return zero-extended ``vp`` neighbors ``left2, left1, right1, right2``."""


    zero1 = jnp.zeros_like(f[..., :1, :])
    zero2 = jnp.zeros_like(f[..., :2, :])
    right1 = jnp.concatenate((f[..., 1:, :], zero1), axis=-2)
    right2 = jnp.concatenate((f[..., 2:, :], zero2), axis=-2)
    left1 = jnp.concatenate((zero1, f[..., :-1, :]), axis=-2)
    left2 = jnp.concatenate((zero2, f[..., :-2, :]), axis=-2)
    return left2, left1, right1, right2


def centered_derivative_4th(f, vp):
    """Fourth-order centered derivative in parallel velocity with zero ghosts."""

    left2, left1, right1, right2 = vp_neighbor_arrays(f)
    return (-right2 / 12.0 + 2.0 * right1 / 3.0 - 2.0 * left1 / 3.0 + left2 / 12.0) / (vp[1] - vp[0])


def hyperdiffusion_4th(f, prefac_hyp_vp):
    """Fourth-order ``vp`` hyperdiffusion term with zero ghost values."""

    left2, left1, right1, right2 = vp_neighbor_arrays(f)
    return -prefac_hyp_vp * (left2 - 4.0 * left1 + 6.0 * f - 4.0 * right1 + right2)


def shifted_derivative_reduction(values, vp, reducer):
    """Apply a centered derivative stencil while reducing each shifted source.

    ``reducer(target_slice, source_values)`` must return an array that can be
    accumulated into the caller's reduced output.  This avoids materializing a
    full ``df/dvp`` when only velocity-integrated derivative moments are needed.
    """

    inv_dv = 1.0 / (vp[1] - vp[0])
    out = None
    for offset, coefficient in CENTERED_4TH_OFFSETS:
        target_v, source_v = vp_shift_slices(offset)
        term = coefficient * inv_dv * reducer(target_v, values[..., source_v, :])
        out = term if out is None else out + term
    return out


def shifted_hyperdiffusion_reduction(values, prefac_hyp_vp, reducer):
    """Apply the ``vp`` hyperdiffusion stencil while reducing shifted sources.

    ``reducer(target_slice, source_values)`` is evaluated for the target rows
    where each zero-padded shifted source contributes.  This implements the
    same discrete operator as ``hyperdiffusion_4th`` without materializing the
    full hyperdiffusion array.
    """

    out = None
    for offset, coefficient in HYPERDIFFUSION_4TH_OFFSETS:
        target_v, source_v = vp_shift_slices(offset)
        term = -prefac_hyp_vp * coefficient * reducer(target_v, values[..., source_v, :])
        out = term if out is None else out + term
    return out
