"""Build field-line tracing and mapping products for preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from refactor.preprocessing.equilibrium import (
    TWO_PI,
    NumericalEquilibriumReference,
    evaluate_derived_geometry,
    evaluate_fields,
    read_reference_equilibrium,
)
from .mapping import (
    MeshPlane,
    build_maps_on_mesh,
    build_maps_on_mesh_cupy,
    build_map_csr,
    build_not_in_target,
    build_parcon_array,
    build_parcon_array_cupy,
    csr_row_has_entries,
    csr_row_has_entries_cupy,
    mesh_plane_from_netcdf,
)
from .tracing import fieldline_length


MAP_SPECS = (
    ("map_positive1_plane001", "fll_positive1", "parcon_positive1", 1.0),
    ("map_positive2_plane001", "fll_positive2", "parcon_positive2", 2.0),
    ("map_negative1_plane001", "fll_negative1", "parcon_negative1", -1.0),
    ("map_negative2_plane001", "fll_negative2", "parcon_negative2", -2.0),
)


@dataclass(frozen=True)
class EquilibriumMeshProducts:
    """Equilibrium-derived products sampled on one PARALLAX R/Z mesh plane."""

    reference: NumericalEquilibriumReference
    mesh_plane: MeshPlane
    phi: np.ndarray
    phi_spacing: float
    fields: dict[str, np.ndarray]
    derived_geometry: dict[str, np.ndarray]
    fieldline_lengths: dict[str, np.ndarray]
    map_matrices: dict[str, dict[str, np.ndarray]]
    not_in_target: np.ndarray | None
    maps_on_mesh: np.ndarray | None
    parcon: dict[str, np.ndarray]
    metadata: dict[str, Any]


def read_equilibrium_reference_for_mesh(
    equilibrium_path: Path,
    *,
    l_ref: float,
    b_ref: float,
    flip_z: bool = True,
    poloidal_field_factor: float = 1.0,
    spline_degree: int = 3,
    spline_backend: str = "scipy",
) -> NumericalEquilibriumReference:
    """Read the NC equilibrium with the normalization used by GENEX mesh dumps."""

    return read_reference_equilibrium(
        Path(equilibrium_path),
        flip_z=flip_z,
        poloidal_field_factor=poloidal_field_factor,
        spline_degree=spline_degree,
        psi_dump_norm_fac=TWO_PI * float(l_ref) * float(l_ref) * float(b_ref),
        spline_backend=spline_backend,
    )


def build_equilibrium_mesh_products(
    *,
    mesh: Any,
    reference: NumericalEquilibriumReference,
    phi_index: int = 0,
    intorder: int = 3,
    rk4_substeps: int = 1,
    audit_maps: bool = True,
    zero_unmapped_fll: bool = False,
    geometry_backend: str = "numpy",
) -> EquilibriumMeshProducts:
    """Build the canonical equilibrium product bundle for one mesh plane.

    The input ``mesh`` is a loaded GENEX/PARALLAX ``mesh.nc`` dataset.  Its mesh
    topology is used as the sampling grid; fields, field-line lengths, map CSR,
    and parcon masks are rebuilt from ``reference``.
    """

    backend = str(geometry_backend).lower()
    if backend not in {"numpy", "cupy"}:
        raise ValueError(f"unknown geometry backend: {geometry_backend!r}")
    if backend == "cupy":
        _require_cupy()

    mesh_plane = mesh_plane_from_netcdf(mesh, phi_index)
    phi = np.asarray(mesh["phi_grid"]["phi"][:], dtype=np.float64)
    phi_spacing = float(phi[1] - phi[0])

    fields = evaluate_fields(reference, mesh_plane.r, mesh_plane.z)
    derived_geometry = evaluate_derived_geometry(reference, mesh_plane.r, mesh_plane.z)

    fieldline_lengths: dict[str, np.ndarray] = {}
    map_matrices: dict[str, dict[str, np.ndarray]] = {}
    for map_name, fll_name, _parcon_name, multiplier in MAP_SPECS:
        dphi = multiplier * phi_spacing
        fieldline_lengths[fll_name] = np.abs(
            fieldline_length(
                reference,
                mesh_plane.r,
                mesh_plane.z,
                dphi,
                substeps=rk4_substeps,
            )
        )
        if audit_maps:
            map_matrices[map_name] = build_map_csr(
                reference,
                mesh_plane,
                dphi,
                intorder=intorder,
                rk4_substeps=rk4_substeps,
            )

    not_in_target = None
    maps_on_mesh = None
    parcon: dict[str, np.ndarray] = {}
    required_map_names = tuple(spec[0] for spec in MAP_SPECS)
    if all(name in map_matrices for name in required_map_names):
        district = np.asarray(
            mesh["multigrid"]["multigrid_plane001"]["mesh_lvl_001"]["district"][:],
            dtype=np.int64,
        )
        not_filler = np.asarray(mesh["RZ_grid"]["not_filler"][phi_index, :], dtype=np.float64)
        not_in_target = build_not_in_target(reference, mesh_plane, district, not_filler)
        if backend == "cupy":
            maps_on_mesh = build_maps_on_mesh_cupy(tuple(map_matrices[name] for name in required_map_names))
        else:
            maps_on_mesh = build_maps_on_mesh(tuple(map_matrices[name] for name in required_map_names))
        for map_name, _fll_name, parcon_name, _multiplier in MAP_SPECS:
            if backend == "cupy":
                parcon[parcon_name] = build_parcon_array_cupy(not_in_target, map_matrices[map_name])
            else:
                parcon[parcon_name] = build_parcon_array(not_in_target, map_matrices[map_name])

    if zero_unmapped_fll:
        if maps_on_mesh is not None:
            keep = maps_on_mesh != 0.0
            for fll_name in fieldline_lengths:
                fieldline_lengths[fll_name] = np.where(keep, fieldline_lengths[fll_name], 0.0)
        else:
            for map_name, fll_name, _parcon_name, _multiplier in MAP_SPECS:
                if map_name in map_matrices:
                    keep = (
                        csr_row_has_entries_cupy(map_matrices[map_name])
                        if backend == "cupy"
                        else csr_row_has_entries(map_matrices[map_name])
                    )
                    fieldline_lengths[fll_name] = np.where(keep, fieldline_lengths[fll_name], 0.0)

    metadata = {
        "schema": "genejax.refactor.geometry.mesh_products.v1",
        "phi_index": int(phi_index),
        "intorder": int(intorder),
        "rk4_substeps": int(rk4_substeps),
        "audit_maps": bool(audit_maps),
        "zero_unmapped_fll": bool(zero_unmapped_fll),
        "geometry_backend": backend,
    }
    return EquilibriumMeshProducts(
        reference=reference,
        mesh_plane=mesh_plane,
        phi=phi,
        phi_spacing=phi_spacing,
        fields=fields,
        derived_geometry=derived_geometry,
        fieldline_lengths=fieldline_lengths,
        map_matrices=map_matrices,
        not_in_target=not_in_target,
        maps_on_mesh=maps_on_mesh,
        parcon=parcon,
        metadata=metadata,
    )


def _require_cupy() -> None:
    try:
        import cupy  # noqa: F401
        import cupyx.scipy.sparse  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "geometry_backend='cupy' requires cupy and cupyx.scipy.sparse to be installed"
        ) from exc
