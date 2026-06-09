"""Geometry-domain data records."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from genejax_refactor.equilibrium.types import (
    DISTRICT_CLOSED,
    DISTRICT_CORE,
    DISTRICT_DOME,
    DISTRICT_OUT,
    DISTRICT_PRIVFLUX,
    DISTRICT_SOL,
    DISTRICT_WALL,
    SOLVED_DISTRICTS,
    FluxRegion,
    GridLimits,
    NumericalEquilibrium2D,
)


@dataclass(frozen=True)
class DomainGrid:
    """Regular R/Z domain grid and region masks derived from an equilibrium."""

    r: np.ndarray
    z: np.ndarray
    rr: np.ndarray
    zz: np.ndarray
    psi: np.ndarray
    rho: np.ndarray
    district: np.ndarray
    active_mask: np.ndarray
    ghost_mask: np.ndarray
    computational_mask: np.ndarray
    target_mask: np.ndarray
    metadata: tuple[tuple[str, object], ...]


@dataclass(frozen=True)
class GeometryFields:
    """Equilibrium-derived geometry sampled on grid or point coordinates."""

    r: np.ndarray
    z: np.ndarray
    psi: np.ndarray
    psi_norm: np.ndarray
    rho: np.ndarray
    b_r: np.ndarray
    b_z: np.ndarray
    b_tor: np.ndarray
    abs_b: np.ndarray
    normb_r: np.ndarray
    normb_z: np.ndarray
    normb_tor: np.ndarray
    normb_tor_times_r: np.ndarray
    curl_normb_y: np.ndarray
    inv_g: np.ndarray
    dgyxdy_over_g: np.ndarray
    dgyzdy_over_g: np.ndarray
    dgyxdz_over_g: np.ndarray
    dgyzdx_over_g: np.ndarray
    dabs_b_dr: np.ndarray
    dabs_b_dy: np.ndarray
    dabs_b_dz: np.ndarray
    psi_norm_fac: float
    psi_lo: float
    psi_up: float
    abs_b_max: float


__all__ = [
    "DISTRICT_CLOSED",
    "DISTRICT_CORE",
    "DISTRICT_DOME",
    "DISTRICT_OUT",
    "DISTRICT_PRIVFLUX",
    "DISTRICT_SOL",
    "DISTRICT_WALL",
    "SOLVED_DISTRICTS",
    "DomainGrid",
    "FluxRegion",
    "GeometryFields",
    "GridLimits",
    "NumericalEquilibrium2D",
]
