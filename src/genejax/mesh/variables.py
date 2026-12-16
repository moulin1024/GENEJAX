"""Helpers for reading and writing legacy phi-by-RZ mesh variables."""

from __future__ import annotations

from typing import Any

import numpy as np


def read_phi_variable(variable: Any, phi_index: int, *, dtype=None) -> np.ndarray:
    """Read one toroidal plane slice from a ``(dim_phi, dim_RZ)`` NetCDF variable."""
    return np.asarray(variable[int(phi_index), :], dtype=dtype)


def write_phi_variable(variable: Any, phi_index: int, values: np.ndarray) -> None:
    """Write one toroidal plane slice into a ``(dim_phi, dim_RZ)`` NetCDF variable."""
    variable[int(phi_index), :] = values


def write_axisymmetric_variable(variable: Any, phi_indices: tuple[int, ...], values: np.ndarray) -> None:
    """Broadcast a 1-D R-Z profile across ``phi_indices`` in a NetCDF variable."""
    if not phi_indices:
        return
    values_arr = np.asarray(values)
    variable[_phi_selector(variable, phi_indices), :] = np.broadcast_to(
        values_arr,
        (len(phi_indices), values_arr.size),
    )


def _phi_selector(variable: Any, phi_indices: tuple[int, ...]):
    n_phi = int(variable.shape[0])
    if phi_indices == tuple(range(n_phi)):
        return slice(None)
    return np.asarray(phi_indices, dtype=np.int64)
