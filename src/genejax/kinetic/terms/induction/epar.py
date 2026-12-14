"""Parallel-electric-field induction subterms."""

from __future__ import annotations

import jax.numpy as jnp

from genejax.kinetic.terms.induction.contract import InductionArrays

CENTERED_4TH_OFFSETS = (
    (2, -1.0 / 12.0),
    (1, 2.0 / 3.0),
    (-1, -2.0 / 3.0),
    (-2, 1.0 / 12.0),
)


def induction_epar_rhs(epar, coefficient):
    """Return the dynamic induction RHS contribution ``coefficient * epar``."""

    return coefficient * epar


def expand_epar_for_distribution(epar, distribution):
    """Expand an ``epar`` field so it can broadcast against a distribution."""

    if epar.ndim == distribution.ndim:
        return epar
    if distribution.ndim == 5 and epar.ndim == 2:
        return epar[:, None, :, None, None]
    if distribution.ndim == 6 and epar.ndim == 3:
        return epar[:, None, :, :, None, None]
    raise ValueError(
        "epar field must be broadcastable to distribution; "
        f"got epar rank {epar.ndim} and distribution rank {distribution.ndim}"
    )


def dynamic_induction_rhs_from_distribution(distribution, epar, arrays: InductionArrays):
    """Compute current GeneJAX explicit-induction RHS from ``f`` and ``epar``."""

    return accumulate_dynamic_induction(jnp.zeros_like(distribution), distribution, epar, arrays)


def accumulate_dynamic_induction(out, distribution, epar, arrays: InductionArrays, *, vp_halos=None, dfdvp=None):
    """Add induction, optionally using a derivative of the unchanged endpoint f.

    The default preserves stencil order. Reuse applies the field coefficient
    after the derivative sum and can change floating-point rounding.
    """

    charge = arrays["charge"]
    mass = arrays["mass"]
    temp_scaling = arrays["temp_scaling"]
    is_compute = arrays["is_compute"]
    prefac_norm = charge / jnp.sqrt(2.0 * mass * temp_scaling)
    if distribution.ndim == 6:
        raise NotImplementedError("structured dynamic induction is not implemented in the solver runtime yet")
    if distribution.ndim != 5 or epar.ndim != 2:
        raise ValueError(
            "dynamic induction expects distribution shape (n_phi, n_species, n_mesh, n_vp, n_mu) "
            "and epar shape (n_phi, n_mesh)"
        )
    psolver = (
        prefac_norm[None, :, None, None, None]
        * epar[:, None, :, None, None]
        * is_compute[None, None, :, None, None]
    )
    if dfdvp is not None:
        if dfdvp.shape != distribution.shape:
            raise ValueError("retained velocity derivative must match distribution shape")
        return out + psolver * dfdvp
    inv_dv = arrays.get("inv_dv", 1.0 / (arrays["vp"][1] - arrays["vp"][0]))
    if vp_halos is not None or distribution.shape[-2] >= 2:
        from genejax.math_ops.stencils import vp_shift_with_halos
        halos = vp_halos
        if halos is None:
            zero = jnp.zeros_like(distribution[..., :2, :])
            halos = (zero, zero)
        for offset, coefficient in CENTERED_4TH_OFFSETS:
            out = out + coefficient * inv_dv * psolver * vp_shift_with_halos(distribution, halos, offset)
        return out
    for offset, coefficient in CENTERED_4TH_OFFSETS:
        target_v, source_v = vp_shift_slices(offset)
        out = out.at[:, :, :, target_v, :].add(
            coefficient * inv_dv * psolver * distribution[:, :, :, source_v, :]
        )
    return out


def vp_shift_slices(offset: int) -> tuple[slice, slice]:
    """Return target/source slices for a centered ``vp`` stencil offset."""

    if offset == 2:
        return slice(None, -2), slice(2, None)
    if offset == 1:
        return slice(None, -1), slice(1, None)
    if offset == -1:
        return slice(1, None), slice(None, -1)
    if offset == -2:
        return slice(2, None), slice(None, -2)
    raise ValueError(f"unsupported vp offset {offset}")
