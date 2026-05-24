"""Helpers for reading and writing legacy or compressed mesh variables."""

from __future__ import annotations

from typing import Any

import numpy as np


def is_axisymmetric_variable(variable: Any) -> bool:
    return len(variable.dimensions) == 1


def read_phi_variable(variable: Any, phi_index: int, *, dtype=None) -> np.ndarray:
    values = variable[:] if is_axisymmetric_variable(variable) else variable[int(phi_index), :]
    return np.asarray(values, dtype=dtype)


def read_all_phi_variable(variable: Any, n_phi: int, *, dtype=None) -> np.ndarray:
    if is_axisymmetric_variable(variable):
        values = np.asarray(variable[:], dtype=dtype)
        return np.broadcast_to(values, (int(n_phi), values.size))
    return np.asarray(variable[:], dtype=dtype)


def write_phi_variable(variable: Any, phi_index: int, values: np.ndarray) -> None:
    if is_axisymmetric_variable(variable):
        variable[:] = values
    else:
        variable[int(phi_index), :] = values


def write_axisymmetric_variable(variable: Any, phi_indices: tuple[int, ...], values: np.ndarray) -> None:
    if not phi_indices:
        return
    if is_axisymmetric_variable(variable):
        variable[:] = values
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
