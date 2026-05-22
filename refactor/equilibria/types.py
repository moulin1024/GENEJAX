"""Immutable equilibrium data records for the refactor package."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


DISTRICT_CORE = 813
DISTRICT_CLOSED = 814
DISTRICT_SOL = 815
DISTRICT_PRIVFLUX = 816
DISTRICT_WALL = 817
DISTRICT_DOME = 818
DISTRICT_OUT = 819

SOLVED_DISTRICTS = (DISTRICT_CLOSED, DISTRICT_SOL, DISTRICT_PRIVFLUX)


@dataclass(frozen=True)
class FluxRegion:
    """Optional polygon-local rho limits from the ``Psi_limits`` group."""

    polygon: np.ndarray
    local_rho_min: float
    local_rho_max: float
    use_local_min: bool
    use_local_max: bool


@dataclass(frozen=True)
class GridLimits:
    """Grid and interpolation limits stored in the equilibrium NetCDF file."""

    spline_rmin: float
    spline_rmax: float
    spline_zmin: float
    spline_zmax: float
    grid_rmin: float
    grid_rmax: float
    grid_zmin: float
    grid_zmax: float


@dataclass(frozen=True)
class NumericalEquilibrium2D:
    """Axisymmetric numerical equilibrium loaded from the current GeneJAX NC schema.

    The source ``psi`` array is stored exactly as in the file, with dimensions
    ``(Z, R)``. Evaluation helpers own the axis-order conversion.
    """

    r_src: np.ndarray
    z_src: np.ndarray
    psi_zr: np.ndarray
    psi_axis: float
    psi_separatrix: float
    rho_min: float
    rho_max: float
    magnetic_axis_r: float
    magnetic_axis_z: float
    x_point_r: float
    x_point_z: float
    axis_btor: float
    toroidal_field_invert: int
    poloidal_field_factor: float
    grid_limits: GridLimits
    vessel_polygon: np.ndarray | None
    vessel_polygon_invert: bool
    exclusion_polygon: np.ndarray | None
    exclusion_polygon_invert: bool
    flux_regions: tuple[FluxRegion, ...]
    metadata: tuple[tuple[str, Any], ...]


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
    metadata: tuple[tuple[str, Any], ...]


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
