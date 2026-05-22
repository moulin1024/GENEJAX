"""Reader for the ITER_q10.nc / TCV-X21.nc numerical equilibrium schema."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import netCDF4
import numpy as np

from .types import FluxRegion, GridLimits, NumericalEquilibrium2D


def _attrs(group: netCDF4.Group) -> dict[str, Any]:
    return {name: group.getncattr(name) for name in group.ncattrs()}


def _freeze_metadata(metadata: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(metadata.items(), key=lambda item: item[0]))


def _read_polygon(group: netCDF4.Group) -> np.ndarray:
    return np.column_stack(
        (
            np.asarray(group.variables["R_points"][:], dtype=np.float64),
            np.asarray(group.variables["Z_points"][:], dtype=np.float64),
        )
    )


def _optional_attr(attrs: dict[str, Any], canonical: str, legacy: str) -> Any:
    return attrs[canonical] if canonical in attrs else attrs[legacy]


def _grid_limits(attrs: dict[str, Any]) -> GridLimits:
    return GridLimits(
        spline_rmin=float(attrs["spline_rmin"]),
        spline_rmax=float(attrs["spline_rmax"]),
        spline_zmin=float(attrs["spline_zmin"]),
        spline_zmax=float(attrs["spline_zmax"]),
        grid_rmin=float(attrs["grid_rmin"]),
        grid_rmax=float(attrs["grid_rmax"]),
        grid_zmin=float(attrs["grid_zmin"]),
        grid_zmax=float(attrs["grid_zmax"]),
    )


def read_numerical_equilibrium_2d(path: Path) -> NumericalEquilibrium2D:
    """Read the current GeneJAX numerical-equilibrium NetCDF schema.

    Supported inputs are the schema used by ``ITER_q10.nc`` and ``TCV-X21.nc``:
    ``Magnetic_geometry``, ``Psi_limits``, ``Grid_limits``,
    ``divertor_polygon``, and ``exclusion_polygon``.
    """

    path = Path(path)
    with netCDF4.Dataset(path, "r") as ds:
        required_groups = {"Magnetic_geometry", "Psi_limits", "Grid_limits"}
        missing = sorted(required_groups.difference(ds.groups))
        if missing:
            raise ValueError(f"{path} is missing NetCDF groups: {missing}")

        geom = ds.groups["Magnetic_geometry"]
        psi_limits = ds.groups["Psi_limits"]
        grid_limits = ds.groups["Grid_limits"]

        r_src = np.asarray(geom.variables["R"][:], dtype=np.float64)
        z_src = np.asarray(geom.variables["Z"][:], dtype=np.float64)
        psi_zr = np.asarray(geom.variables["psi"][:], dtype=np.float64)
        if psi_zr.shape != (z_src.size, r_src.size):
            raise ValueError(
                "Magnetic_geometry/psi must have dimensions (Z, R); "
                f"got {psi_zr.shape}, expected {(z_src.size, r_src.size)}"
            )

        geom_attrs = _attrs(geom)
        psi_attrs = _attrs(psi_limits)
        grid_attrs = _attrs(grid_limits)

        vessel_polygon = None
        vessel_polygon_invert = False
        if "divertor_polygon" in ds.groups:
            group = ds.groups["divertor_polygon"]
            vessel_polygon = _read_polygon(group)
            vessel_polygon_invert = bool(int(group.getncattr("invert")))

        exclusion_polygon = None
        exclusion_polygon_invert = False
        if "exclusion_polygon" in ds.groups:
            group = ds.groups["exclusion_polygon"]
            exclusion_polygon = _read_polygon(group)
            exclusion_polygon_invert = bool(int(group.getncattr("invert")))

        flux_regions: list[FluxRegion] = []
        for group in psi_limits.groups.values():
            attrs = _attrs(group)
            flux_regions.append(
                FluxRegion(
                    polygon=_read_polygon(group),
                    local_rho_min=float(attrs.get("local_rho_min", 0.0)),
                    local_rho_max=float(attrs.get("local_rho_max", 0.0)),
                    use_local_min=bool(int(attrs.get("use_local_min", 0))),
                    use_local_max=bool(int(attrs.get("use_local_max", 0))),
                )
            )

    metadata = {
        "schema": "genejax.refactor.numerical_equilibrium_2d.v1",
        "source_path": str(path),
        "source_groups": ("Magnetic_geometry", "Psi_limits", "Grid_limits"),
        "psi_layout": "(Z, R)",
        "magnetic_axis_units": geom_attrs.get("magnetic_axis_units", ""),
        "x_point_units": geom_attrs.get("x_point_units", ""),
        "axis_btor_units": geom_attrs.get("axis_Btor_units", ""),
        "rho_units": psi_attrs.get("rho_units", ""),
        "psi_units": psi_attrs.get("psi_units", ""),
    }

    return NumericalEquilibrium2D(
        r_src=r_src,
        z_src=z_src,
        psi_zr=psi_zr,
        psi_axis=float(psi_attrs["psi_axis"]),
        psi_separatrix=float(_optional_attr(psi_attrs, "psi_separatrix", "psi_seperatrix")),
        rho_min=float(psi_attrs["rho_min"]),
        rho_max=float(psi_attrs["rho_max"]),
        magnetic_axis_r=float(geom_attrs["magnetic_axis_R"]),
        magnetic_axis_z=float(geom_attrs["magnetic_axis_Z"]),
        x_point_r=float(geom_attrs["x_point_R"]),
        x_point_z=float(geom_attrs["x_point_Z"]),
        axis_btor=abs(float(geom_attrs["axis_Btor"])),
        toroidal_field_invert=int(geom_attrs.get("toroidal_field_invert", 1)),
        poloidal_field_factor=float(geom_attrs.get("poloidal_field_factor", 1.0)),
        grid_limits=_grid_limits(grid_attrs),
        vessel_polygon=vessel_polygon,
        vessel_polygon_invert=vessel_polygon_invert,
        exclusion_polygon=exclusion_polygon,
        exclusion_polygon_invert=exclusion_polygon_invert,
        flux_regions=tuple(flux_regions),
        metadata=_freeze_metadata(metadata),
    )
