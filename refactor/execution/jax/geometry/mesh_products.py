"""GPU-friendly equilibrium mesh product generation."""

from __future__ import annotations

from typing import Any

import numpy as np

from refactor.geometry.mesh_products import EquilibriumMeshProducts, MAP_SPECS
from refactor.geometry.parallax_geometry import NumericalEquilibriumReference
from refactor.geometry.parallax_mapping import (
    MeshPlane,
    build_maps_on_mesh,
    build_not_in_target,
    build_parcon_array,
    csr_row_has_entries,
    mesh_plane_from_netcdf,
    PINFO_INNER,
    _determine_stencil,
    _lagrange_coefficients,
)

from .tracing import (
    equilibrium_to_jax,
    evaluate_derived_geometry_jax,
    evaluate_fields_jax,
    rk4_trace_jax,
    to_numpy_dict,
)


def build_equilibrium_mesh_products_jax(
    *,
    mesh: Any,
    reference: NumericalEquilibriumReference,
    phi_index: int = 0,
    intorder: int = 3,
    rk4_substeps: int = 1,
    audit_maps: bool = True,
    zero_unmapped_fll: bool = False,
) -> EquilibriumMeshProducts:
    """Build PARALLAX-compatible mesh products with JAX tracing kernels.

    The mesh topology and netCDF schema still come from an existing mesh file.
    Expensive equilibrium sampling and field-line RK4 traces are evaluated with
    JAX arrays; host-side code is used only for sparse CSR row construction and
    final netCDF serialization.
    """

    mesh_plane = mesh_plane_from_netcdf(mesh, phi_index)
    phi = np.asarray(mesh["phi_grid"]["phi"][:], dtype=np.float64)
    phi_spacing = float(phi[1] - phi[0])
    eq_jax = equilibrium_to_jax(reference)

    fields = to_numpy_dict(evaluate_fields_jax(eq_jax, mesh_plane.r, mesh_plane.z))
    derived_geometry = to_numpy_dict(evaluate_derived_geometry_jax(eq_jax, mesh_plane.r, mesh_plane.z))

    fieldline_lengths: dict[str, np.ndarray] = {}
    map_matrices: dict[str, dict[str, np.ndarray]] = {}
    endpoints_by_map: dict[str, dict[str, np.ndarray]] = {}
    for map_name, fll_name, _parcon_name, multiplier in MAP_SPECS:
        dphi = multiplier * phi_spacing
        endpoints = _trace_numpy(eq_jax, mesh_plane, dphi, rk4_substeps)
        endpoints_by_map[map_name] = endpoints
        fieldline_lengths[fll_name] = endpoints["arclength"]
        if audit_maps:
            map_matrices[map_name] = _build_map_csr_from_endpoints(
                mesh_plane,
                endpoints,
                intorder=intorder,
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
        maps_on_mesh = build_maps_on_mesh(tuple(map_matrices[name] for name in required_map_names))
        for map_name, _fll_name, parcon_name, _multiplier in MAP_SPECS:
            parcon[parcon_name] = build_parcon_array(not_in_target, map_matrices[map_name])

    if zero_unmapped_fll:
        if maps_on_mesh is not None:
            keep = maps_on_mesh != 0.0
            for fll_name in fieldline_lengths:
                fieldline_lengths[fll_name] = np.where(keep, fieldline_lengths[fll_name], 0.0)
        else:
            for map_name, fll_name, _parcon_name, _multiplier in MAP_SPECS:
                if map_name in map_matrices:
                    keep = csr_row_has_entries(map_matrices[map_name])
                    fieldline_lengths[fll_name] = np.where(keep, fieldline_lengths[fll_name], 0.0)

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
        metadata={
            "schema": "genejax.refactor.execution.jax.geometry.mesh_products.v1",
            "phi_index": int(phi_index),
            "intorder": int(intorder),
            "rk4_substeps": int(rk4_substeps),
            "audit_maps": bool(audit_maps),
            "zero_unmapped_fll": bool(zero_unmapped_fll),
            "tracing_backend": "jax",
        },
    )


def _trace_numpy(eq_jax, mesh_plane: MeshPlane, dphi: float, rk4_substeps: int) -> dict[str, np.ndarray]:
    traced = rk4_trace_jax(eq_jax, mesh_plane.r, mesh_plane.z, float(dphi), int(rk4_substeps))
    return {name: np.asarray(value, dtype=np.float64) for name, value in traced.items()}


def _build_map_csr_from_endpoints(
    mesh: MeshPlane,
    endpoints: dict[str, np.ndarray],
    *,
    intorder: int,
    active_row_pointer: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    row_start = [1]
    j_values: list[int] = []
    val_values: list[float] = []

    for row in range(mesh.r.size):
        if active_row_pointer is not None:
            row_is_active = active_row_pointer[row] < active_row_pointer[row + 1]
        elif mesh.pinfo is not None:
            row_is_active = int(mesh.pinfo[row]) == PINFO_INNER
        else:
            row_is_active = True

        if not row_is_active:
            row_start.append(len(j_values) + 1)
            continue

        order, stencil = _determine_stencil(
            mesh,
            float(endpoints["r"][row]),
            float(endpoints["z"][row]),
            intorder,
        )
        row_entries: dict[int, float] = {}
        if order >= 1:
            lsw = int(stencil[0, 0])
            xsw = mesh.r[lsw - 1]
            ysw = mesh.z[lsw - 1]
            xrel = (endpoints["r"][row] - xsw) / mesh.spacing
            yrel = (endpoints["z"][row] - ysw) / mesh.spacing
            coeffs = _lagrange_coefficients(order, float(xrel), float(yrel))
        elif order == 0:
            coeffs = np.ones((1, 1), dtype=np.float64)
        else:
            coeffs = np.zeros((0, 0), dtype=np.float64)

        for jn in range(stencil.shape[1]):
            for in_ in range(stencil.shape[0]):
                col = int(stencil[in_, jn])
                if col == 0:
                    continue
                row_entries[col] = row_entries.get(col, 0.0) + float(coeffs[in_, jn])

        for col in sorted(row_entries):
            j_values.append(col)
            val_values.append(row_entries[col])
        row_start.append(len(j_values) + 1)

    return {
        "i": np.asarray(row_start, dtype=np.int64),
        "j": np.asarray(j_values, dtype=np.int64),
        "val": np.asarray(val_values, dtype=np.float64),
    }
