"""Parallel-electric-field induction subterms."""

from __future__ import annotations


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
