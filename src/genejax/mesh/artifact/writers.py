"""Write equilibrium-derived products into runtime mesh files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from genejax.equilibrium.types import DISTRICT_CLOSED, DISTRICT_CORE
from genejax.io.params import read_run_config
from genejax.mesh.products import MAP_SPECS, EquilibriumMeshProducts
from genejax.mesh.variables import (
    read_phi_variable,
    write_axisymmetric_variable,
    write_phi_variable,
)


def write_plane_products(mesh: Dataset, products: EquilibriumMeshProducts, phi_index: int) -> None:
    magnetic = mesh["magnetic_field"]
    rz_grid = mesh["RZ_grid"]
    parcon = mesh["parcon"]

    for name, values in products.fields.items():
        if name == "jacobian":
            write_phi_variable(rz_grid["jacobian"], phi_index, np.asarray(values, dtype=np.float64))
        elif name in magnetic.variables:
            write_phi_variable(magnetic[name], phi_index, np.asarray(values, dtype=np.float64))

    for name, values in products.derived_geometry.items():
        if name in magnetic.variables:
            write_phi_variable(magnetic[name], phi_index, np.asarray(values, dtype=np.float64))

    for _map_name, fll_name, parcon_name, _multiplier in MAP_SPECS:
        if fll_name in parcon.variables:
            write_phi_variable(parcon[fll_name], phi_index, np.asarray(products.fieldline_lengths[fll_name], dtype=np.float64))
        if parcon_name in parcon.variables and parcon_name in products.parcon:
            write_phi_variable(parcon[parcon_name], phi_index, np.asarray(products.parcon[parcon_name], dtype=np.int32))

    if products.not_in_target is not None and "not_in_target" in parcon.variables:
        write_phi_variable(parcon["not_in_target"], phi_index, np.asarray(products.not_in_target, dtype=np.float64))
    if products.maps_on_mesh is not None and "maps_on_mesh" in parcon.variables:
        write_phi_variable(parcon["maps_on_mesh"], phi_index, np.asarray(products.maps_on_mesh, dtype=np.float64))


def write_axisymmetric_plane_products(
    mesh: Dataset,
    products: EquilibriumMeshProducts,
    phi_indices: tuple[int, ...],
) -> None:
    if not phi_indices:
        return
    magnetic = mesh["magnetic_field"]
    rz_grid = mesh["RZ_grid"]
    parcon = mesh["parcon"]

    for name, values in products.fields.items():
        values64 = np.asarray(values, dtype=np.float64)
        if name == "jacobian":
            write_axisymmetric_variable(rz_grid["jacobian"], phi_indices, values64)
        elif name in magnetic.variables:
            write_axisymmetric_variable(magnetic[name], phi_indices, values64)

    for name, values in products.derived_geometry.items():
        if name in magnetic.variables:
            values64 = np.asarray(values, dtype=np.float64)
            write_axisymmetric_variable(magnetic[name], phi_indices, values64)

    for _map_name, fll_name, parcon_name, _multiplier in MAP_SPECS:
        if fll_name in parcon.variables:
            values64 = np.asarray(products.fieldline_lengths[fll_name], dtype=np.float64)
            write_axisymmetric_variable(parcon[fll_name], phi_indices, values64)
        if parcon_name in parcon.variables and parcon_name in products.parcon:
            values32 = np.asarray(products.parcon[parcon_name], dtype=np.int32)
            write_axisymmetric_variable(parcon[parcon_name], phi_indices, values32)

    if products.not_in_target is not None and "not_in_target" in parcon.variables:
        values64 = np.asarray(products.not_in_target, dtype=np.float64)
        write_axisymmetric_variable(parcon["not_in_target"], phi_indices, values64)
    if products.maps_on_mesh is not None and "maps_on_mesh" in parcon.variables:
        values64 = np.asarray(products.maps_on_mesh, dtype=np.float64)
        write_axisymmetric_variable(parcon["maps_on_mesh"], phi_indices, values64)


def write_buffer_zone(
    mesh: Dataset,
    products: EquilibriumMeshProducts,
    phi_index: int,
    params_path: Path,
) -> None:
    write_buffer_zone_values(mesh, phi_index, compute_buffer_zone(mesh, products, phi_index, params_path))


def compute_buffer_zone(
    mesh: Dataset,
    products: EquilibriumMeshProducts,
    phi_index: int,
    params_path: Path,
) -> np.ndarray:
    params = read_run_config(params_path)
    size_boundary = int(params.numerical_scheme.buf_zone_size)
    size_axis = int(params.numerical_scheme.buf_zone_size_axis)
    if size_boundary < 0 or size_axis < 0:
        raise ValueError("buffer zone sizes must be non-negative")

    mesh_level = mesh["multigrid"]["multigrid_plane001"]["mesh_lvl_001"]
    index_neighbor = np.asarray(mesh_level["index_neighbor"][:], dtype=np.int32)
    pinfo = np.asarray(mesh_level["pinfo"][:], dtype=np.int32)
    r = np.asarray(products.mesh_plane.r, dtype=np.float64)
    z = np.asarray(products.mesh_plane.z, dtype=np.float64)
    not_ghost = (pinfo == 1).astype(np.float64)
    not_filler = np.ones_like(not_ghost, dtype=np.float64)
    if products.not_in_target is not None:
        not_in_target = np.asarray(products.not_in_target, dtype=np.float64)
    else:
        not_in_target = read_phi_variable(mesh["parcon"]["not_in_target"], phi_index, dtype=np.float64)
    is_compute = (not_in_target * not_ghost * not_filler) == 1.0
    district = np.asarray(mesh_level["district"][:], dtype=np.int32)
    rho = np.asarray(products.fields["rho"], dtype=np.float64)

    buf_zone = np.zeros(pinfo.size, dtype=np.int32)
    boundary_iter = np.zeros(pinfo.size, dtype=np.int32)
    n_iter = int(np.ceil(float(size_boundary) / 2.0)) if size_boundary > 0 else 0
    neighbors = np.asarray(index_neighbor.reshape(pinfo.size, -1), dtype=np.int64) - 1
    valid_neighbors = neighbors >= 0
    safe_neighbors = np.where(valid_neighbors, neighbors, 0)
    for iteration in range(1, n_iter + 1):
        candidates = is_compute & (boundary_iter == 0)
        if iteration == 1:
            touches_boundary = np.any(valid_neighbors & ~is_compute[safe_neighbors], axis=1)
        else:
            touches_boundary = np.any(
                valid_neighbors & (boundary_iter[safe_neighbors] == iteration - 1),
                axis=1,
            )
        boundary_iter[candidates & touches_boundary] = iteration

    rho_center = 0.5 * (float(products.reference.rho_max) + float(params.numerical_equilibrium.rhomin or 0.0))
    is_core = np.isin(district, [DISTRICT_CORE, DISTRICT_CLOSED])
    boundary_mask = boundary_iter > 0
    buf_zone[boundary_mask & is_core & (rho <= rho_center)] = 1
    buf_zone[boundary_mask & ~(is_core & (rho <= rho_center))] = 2

    if size_axis > 0:
        threshold = mesh_spacing_from_level(mesh_level, r, z) * float(size_axis)
        axis_distance = np.sqrt((r - products.reference.r0) ** 2 + (z - products.reference.z0) ** 2)
        axis_mask = is_compute & (buf_zone == 0) & (axis_distance < threshold)
        buf_zone[axis_mask] = 3

    parcon = mesh["parcon"]
    if all(name in parcon.variables for name in ("parcon_positive1", "parcon_positive2", "parcon_negative1", "parcon_negative2")):
        target_mask = is_compute & (buf_zone == 0)
        if all(
            name in products.parcon
            for name in ("parcon_positive1", "parcon_positive2", "parcon_negative1", "parcon_negative2")
        ):
            parcon_positive1 = np.asarray(products.parcon["parcon_positive1"], dtype=np.int32)
            parcon_positive2 = np.asarray(products.parcon["parcon_positive2"], dtype=np.int32)
            parcon_negative1 = np.asarray(products.parcon["parcon_negative1"], dtype=np.int32)
            parcon_negative2 = np.asarray(products.parcon["parcon_negative2"], dtype=np.int32)
        else:
            parcon_positive1 = read_phi_variable(parcon["parcon_positive1"], phi_index, dtype=np.int32)
            parcon_positive2 = read_phi_variable(parcon["parcon_positive2"], phi_index, dtype=np.int32)
            parcon_negative1 = read_phi_variable(parcon["parcon_negative1"], phi_index, dtype=np.int32)
            parcon_negative2 = read_phi_variable(parcon["parcon_negative2"], phi_index, dtype=np.int32)
        target_mask &= (
            (parcon_positive1 == 1)
            | (parcon_positive2 == 1)
            | (parcon_negative1 == 1)
            | (parcon_negative2 == 1)
        )
        buf_zone[target_mask] = 4
    return buf_zone


def write_buffer_zone_values(mesh: Dataset, phi_index: int, values: np.ndarray) -> None:
    write_phi_variable(mesh["RZ_grid"]["buf_zone"], phi_index, np.asarray(values, dtype=np.int32))


def write_axisymmetric_buffer_zone_values(
    mesh: Dataset,
    phi_indices: tuple[int, ...],
    values: np.ndarray,
) -> None:
    if not phi_indices:
        return
    values32 = np.asarray(values, dtype=np.int32)
    write_axisymmetric_variable(mesh["RZ_grid"]["buf_zone"], phi_indices, values32)

def mesh_spacing_from_level(mesh_level, r: np.ndarray, z: np.ndarray) -> float:
    cart_i = np.asarray(mesh_level["cart_i"][:], dtype=np.int32)
    cart_j = np.asarray(mesh_level["cart_j"][:], dtype=np.int32)
    order_i = np.argsort(cart_i)
    dr = np.diff(r[order_i])
    dr = dr[np.abs(np.diff(cart_i[order_i])) == 1]
    order_j = np.argsort(cart_j)
    dz = np.diff(z[order_j])
    dz = dz[np.abs(np.diff(cart_j[order_j])) == 1]
    values = np.concatenate((np.abs(dr), np.abs(dz)))
    values = values[values > 0.0]
    return float(np.median(values)) if values.size else 0.0


def write_map_matrices(mesh: Dataset, products: EquilibriumMeshProducts) -> None:
    if "map_matrices" not in mesh.groups:
        return
    group = mesh["map_matrices"]
    for map_name, csr in products.map_matrices.items():
        if map_name not in group.groups:
            continue
        target = group[map_name]
        assign_same_shape(target["i"], np.asarray(csr["i"], dtype=np.int32), map_name, "i")
        assign_same_shape(target["j"], np.asarray(csr["j"], dtype=np.int32), map_name, "j")
        assign_same_shape(target["val"], np.asarray(csr["val"], dtype=np.float64), map_name, "val")


def write_map_matrix(mesh: Dataset, map_name: str, csr: dict[str, np.ndarray]) -> None:
    group = mesh.groups.get("map_matrices")
    if group is None:
        group = mesh.createGroup("map_matrices")
    if map_name in group.groups:
        target = group[map_name]
        assign_same_shape(target["i"], np.asarray(csr["i"], dtype=np.int32), map_name, "i")
        assign_same_shape(target["j"], np.asarray(csr["j"], dtype=np.int32), map_name, "j")
        assign_same_shape(target["val"], np.asarray(csr["val"], dtype=np.float64), map_name, "val")
        return

    target = group.createGroup(map_name)
    indptr = np.asarray(csr["i"], dtype=np.int32)
    indices = np.asarray(csr["j"], dtype=np.int32)
    values = np.asarray(csr["val"], dtype=np.float64)
    target.createDimension("dimi", int(indptr.size))
    target.createDimension("nnz", int(indices.size))
    target.createVariable("i", "i4", ("dimi",))[:] = indptr
    target.createVariable("j", "i4", ("nnz",))[:] = indices
    target.createVariable("val", "f8", ("nnz",))[:] = values


def create_map_matrices(mesh: Dataset, products: EquilibriumMeshProducts) -> None:
    group = mesh.createGroup("map_matrices")
    for map_name, csr in products.map_matrices.items():
        target = group.createGroup(map_name)
        indptr = np.asarray(csr["i"], dtype=np.int32)
        indices = np.asarray(csr["j"], dtype=np.int32)
        values = np.asarray(csr["val"], dtype=np.float64)
        target.createDimension("dimi", int(indptr.size))
        target.createDimension("nnz", int(indices.size))
        target.createVariable("i", "i4", ("dimi",))[:] = indptr
        target.createVariable("j", "i4", ("nnz",))[:] = indices
        target.createVariable("val", "f8", ("nnz",))[:] = values


def write_not_in_target(mesh: Dataset, phi_index: int, values: np.ndarray) -> None:
    write_phi_variable(mesh["parcon"]["not_in_target"], phi_index, np.asarray(values, dtype=np.float64))


def write_maps_on_mesh(mesh: Dataset, phi_index: int, values: np.ndarray) -> None:
    write_phi_variable(mesh["parcon"]["maps_on_mesh"], phi_index, np.asarray(values, dtype=np.float64))


def write_parcon(mesh: Dataset, phi_index: int, name: str, values: np.ndarray) -> None:
    write_phi_variable(mesh["parcon"][name], phi_index, np.asarray(values, dtype=np.int32))


def mask_fieldline_lengths(mesh: Dataset, phi_index: int, keep: np.ndarray) -> None:
    parcon = mesh["parcon"]
    keep = np.asarray(keep, dtype=bool)
    for _map_name, fll_name, _parcon_name, _multiplier in MAP_SPECS:
        values = np.where(
            keep,
            read_phi_variable(parcon[fll_name], phi_index, dtype=np.float64),
            0.0,
        )
        write_phi_variable(parcon[fll_name], phi_index, values)


def assign_same_shape(variable, values: np.ndarray, group_name: str, variable_name: str) -> None:
    if tuple(variable.shape) != tuple(values.shape):
        raise ValueError(
            f"{group_name}/{variable_name} shape mismatch: template={tuple(variable.shape)} generated={values.shape}"
        )
    variable[:] = values


def write_magnetic_attributes(
    mesh: Dataset,
    reference,
    l_ref: float,
    b_ref: float,
    *,
    abs_b_max: float | None = None,
) -> None:
    if "magnetic_field" not in mesh.groups:
        return
    magnetic = mesh["magnetic_field"]
    psi_norm_fac = float(2.0 * np.pi * float(reference.r0) ** 2 * float(reference.axis_btor))
    magnetic.setncattr("psi_norm_fac", psi_norm_fac)
    magnetic.setncattr("psi_lo", float(reference.psi_axis) / psi_norm_fac)
    magnetic.setncattr("psi_up", float(reference.psi_separatrix) / psi_norm_fac)
    if abs_b_max is None and "absB" in magnetic.variables:
        abs_b = np.asarray(magnetic["absB"][:], dtype=np.float64)
        if "RZ_grid" in mesh.groups and "not_filler" in mesh["RZ_grid"].variables:
            not_filler = np.asarray(mesh["RZ_grid"]["not_filler"][:], dtype=np.float64)
            valid = abs_b[not_filler == 1.0]
            abs_b_max = float(np.max(valid)) if valid.size > 0 else 0.0
        else:
            abs_b_max = float(np.max(abs_b))
    if abs_b_max is not None:
        magnetic.setncattr("absB_max", float(abs_b_max))
