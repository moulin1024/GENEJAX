"""Build field-line tracing and mapping products from equilibrium geometry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from genejax_refactor.mesh.variables import read_phi_variable
from genejax_refactor.equilibrium import (
    TWO_PI,
    NumericalEquilibriumReference,
    evaluate_derived_geometry,
    evaluate_fields,
    read_reference_equilibrium,
)
from .mapping import (
    MeshPlane,
    PINFO_INNER,
    build_maps_on_mesh,
    build_maps_on_mesh_cupy,
    build_map_csr,
    build_map_csr_cupy,
    build_not_in_target,
    build_parcon_array,
    build_parcon_array_cupy,
    csr_row_has_entries,
    csr_row_has_entries_cupy,
    mesh_plane_from_netcdf,
)
from .tracing import trace_fieldline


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
    fieldline_endpoints: dict[str, dict[str, Any]]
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
    spline_backend: str = "parallax-numpy",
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
    mesh_plane: MeshPlane | None = None,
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

    stage_start = perf_counter()
    mesh_plane = mesh_plane_from_netcdf(mesh, phi_index) if mesh_plane is None else mesh_plane
    phi = np.asarray(mesh["phi_grid"]["phi"][:], dtype=np.float64)
    phi_spacing = float(phi[1] - phi[0])
    timings: dict[str, float] = {"mesh_plane": perf_counter() - stage_start}

    stage_start = perf_counter()
    fields = evaluate_fields(reference, mesh_plane.r, mesh_plane.z)
    timings["fields"] = perf_counter() - stage_start
    stage_start = perf_counter()
    derived_geometry = evaluate_derived_geometry(reference, mesh_plane.r, mesh_plane.z)
    timings["derived_geometry"] = perf_counter() - stage_start

    fieldline_lengths: dict[str, np.ndarray] = {}
    fieldline_endpoints: dict[str, dict[str, Any]] = {}
    map_matrices: dict[str, dict[str, np.ndarray]] = {}
    for map_name, fll_name, _parcon_name, multiplier in MAP_SPECS:
        dphi = multiplier * phi_spacing
        stage_start = perf_counter()
        endpoints = trace_fieldline(
            reference,
            mesh_plane.r,
            mesh_plane.z,
            dphi,
            substeps=rk4_substeps,
            return_cupy=backend == "cupy",
        )
        timings[f"trace:{map_name}"] = perf_counter() - stage_start
        fieldline_endpoints[map_name] = endpoints
        if backend == "cupy":
            import cupy as cp

            stage_start = perf_counter()
            fieldline_lengths[fll_name] = cp.asnumpy(cp.abs(endpoints["arclength"]))
            timings[f"fll_copy:{map_name}"] = perf_counter() - stage_start
        else:
            fieldline_lengths[fll_name] = np.abs(np.asarray(endpoints["arclength"], dtype=np.float64))
        if audit_maps:
            map_builder = build_map_csr_cupy if backend == "cupy" else build_map_csr
            stage_start = perf_counter()
            map_matrices[map_name] = map_builder(
                reference,
                mesh_plane,
                dphi,
                intorder=intorder,
                rk4_substeps=rk4_substeps,
                endpoints=endpoints,
            )
            timings[f"map:{map_name}"] = perf_counter() - stage_start

    not_in_target = None
    maps_on_mesh = None
    parcon: dict[str, np.ndarray] = {}
    required_map_names = tuple(spec[0] for spec in MAP_SPECS)
    if all(name in map_matrices for name in required_map_names):
        stage_start = perf_counter()
        district = np.asarray(
            mesh["multigrid"]["multigrid_plane001"]["mesh_lvl_001"]["district"][:],
            dtype=np.int64,
        )
        not_filler = read_phi_variable(mesh["RZ_grid"]["not_filler"], phi_index, dtype=np.float64)
        not_in_target = build_not_in_target(reference, mesh_plane, district, not_filler)
        timings["not_in_target"] = perf_counter() - stage_start
        stage_start = perf_counter()
        if backend == "cupy":
            maps_on_mesh = build_maps_on_mesh_cupy(tuple(map_matrices[name] for name in required_map_names))
        else:
            maps_on_mesh = build_maps_on_mesh(tuple(map_matrices[name] for name in required_map_names))
        timings["maps_on_mesh"] = perf_counter() - stage_start
        for map_name, _fll_name, parcon_name, _multiplier in MAP_SPECS:
            stage_start = perf_counter()
            if backend == "cupy":
                parcon[parcon_name] = build_parcon_array_cupy(not_in_target, map_matrices[map_name])
            else:
                parcon[parcon_name] = build_parcon_array(not_in_target, map_matrices[map_name])
            timings[f"parcon:{map_name}"] = perf_counter() - stage_start

    if mesh_plane.pinfo is not None:
        inner_rows = np.asarray(mesh_plane.pinfo, dtype=np.int64) == PINFO_INNER
        for fll_name in fieldline_lengths:
            fieldline_lengths[fll_name] = np.where(inner_rows, fieldline_lengths[fll_name], 0.0)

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
        "schema": "genejax_refactor.mesh.products.v1",
        "phi_index": int(phi_index),
        "intorder": int(intorder),
        "rk4_substeps": int(rk4_substeps),
        "audit_maps": bool(audit_maps),
        "zero_unmapped_fll": bool(zero_unmapped_fll),
        "geometry_backend": backend,
        "timings": timings,
    }
    return EquilibriumMeshProducts(
        reference=reference,
        mesh_plane=mesh_plane,
        phi=phi,
        phi_spacing=phi_spacing,
        fields=fields,
        derived_geometry=derived_geometry,
        fieldline_lengths=fieldline_lengths,
        fieldline_endpoints=fieldline_endpoints,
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
