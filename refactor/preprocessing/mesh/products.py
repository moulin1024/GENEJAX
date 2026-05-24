"""Write equilibrium-derived products into runtime mesh files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from refactor.preprocessing.equilibrium.types import DISTRICT_CLOSED, DISTRICT_CORE
from refactor.runtime.config import read_run_config

from .fieldline import MAP_SPECS, EquilibriumMeshProducts


def write_plane_products(mesh: Dataset, products: EquilibriumMeshProducts, phi_index: int) -> None:
    magnetic = mesh["magnetic_field"]
    rz_grid = mesh["RZ_grid"]
    parcon = mesh["parcon"]

    for name, values in products.fields.items():
        if name == "jacobian":
            rz_grid["jacobian"][phi_index, :] = np.asarray(values, dtype=np.float64)
        elif name in magnetic.variables:
            magnetic[name][phi_index, :] = np.asarray(values, dtype=np.float64)

    for name, values in products.derived_geometry.items():
        if name in magnetic.variables:
            magnetic[name][phi_index, :] = np.asarray(values, dtype=np.float64)

    for _map_name, fll_name, parcon_name, _multiplier in MAP_SPECS:
        if fll_name in parcon.variables:
            parcon[fll_name][phi_index, :] = np.asarray(products.fieldline_lengths[fll_name], dtype=np.float64)
        if parcon_name in parcon.variables and parcon_name in products.parcon:
            parcon[parcon_name][phi_index, :] = np.asarray(products.parcon[parcon_name], dtype=np.int32)

    if products.not_in_target is not None and "not_in_target" in parcon.variables:
        parcon["not_in_target"][phi_index, :] = np.asarray(products.not_in_target, dtype=np.float64)
    if products.maps_on_mesh is not None and "maps_on_mesh" in parcon.variables:
        parcon["maps_on_mesh"][phi_index, :] = np.asarray(products.maps_on_mesh, dtype=np.float64)


def write_buffer_zone(
    mesh: Dataset,
    products: EquilibriumMeshProducts,
    phi_index: int,
    params_path: Path,
) -> None:
    params = read_run_config(params_path)
    size_boundary = int(params.numerical_scheme.buf_zone_size)
    size_axis = int(params.numerical_scheme.buf_zone_size_axis)
    if size_boundary < 0 or size_axis < 0:
        raise ValueError("buffer zone sizes must be non-negative")

    mesh_level = mesh["multigrid"]["multigrid_plane001"]["mesh_lvl_001"]
    index_neighbor = np.asarray(mesh_level["index_neighbor"][:], dtype=np.int32)
    pinfo = np.asarray(mesh_level["pinfo"][:], dtype=np.int32)
    r = np.asarray(mesh["RZ_grid"]["R"][phi_index, :], dtype=np.float64)
    z = np.asarray(mesh["RZ_grid"]["Z"][phi_index, :], dtype=np.float64)
    not_ghost = np.asarray(mesh["RZ_grid"]["not_ghost"][phi_index, :], dtype=np.float64)
    not_filler = np.asarray(mesh["RZ_grid"]["not_filler"][phi_index, :], dtype=np.float64)
    not_in_target = np.asarray(mesh["parcon"]["not_in_target"][phi_index, :], dtype=np.float64)
    is_compute = (not_in_target * not_ghost * not_filler) == 1.0
    district = np.asarray(mesh_level["district"][:], dtype=np.int32)
    rho = np.asarray(products.fields["rho"], dtype=np.float64)

    buf_zone = np.zeros(pinfo.size, dtype=np.int32)
    boundary_iter = np.zeros(pinfo.size, dtype=np.int32)
    n_iter = int(np.ceil(float(size_boundary) / 2.0)) if size_boundary > 0 else 0
    for iteration in range(1, n_iter + 1):
        for idx0 in range(pinfo.size):
            if not is_compute[idx0] or boundary_iter[idx0] != 0:
                continue
            neighbors = index_neighbor[idx0].ravel()
            valid = neighbors[neighbors > 0] - 1
            if iteration == 1:
                if np.any(~is_compute[valid]):
                    boundary_iter[idx0] = iteration
            elif np.any(boundary_iter[valid] == iteration - 1):
                boundary_iter[idx0] = iteration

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
        target_mask &= (
            (np.asarray(parcon["parcon_positive1"][phi_index, :], dtype=np.int32) == 1)
            | (np.asarray(parcon["parcon_positive2"][phi_index, :], dtype=np.int32) == 1)
            | (np.asarray(parcon["parcon_negative1"][phi_index, :], dtype=np.int32) == 1)
            | (np.asarray(parcon["parcon_negative2"][phi_index, :], dtype=np.int32) == 1)
        )
        buf_zone[target_mask] = 4

    mesh["RZ_grid"]["buf_zone"][phi_index, :] = buf_zone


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
    mesh["parcon"]["not_in_target"][phi_index, :] = np.asarray(values, dtype=np.float64)


def write_maps_on_mesh(mesh: Dataset, phi_index: int, values: np.ndarray) -> None:
    mesh["parcon"]["maps_on_mesh"][phi_index, :] = np.asarray(values, dtype=np.float64)


def write_parcon(mesh: Dataset, phi_index: int, name: str, values: np.ndarray) -> None:
    mesh["parcon"][name][phi_index, :] = np.asarray(values, dtype=np.int32)


def mask_fieldline_lengths(mesh: Dataset, phi_index: int, keep: np.ndarray) -> None:
    parcon = mesh["parcon"]
    keep = np.asarray(keep, dtype=bool)
    for _map_name, fll_name, _parcon_name, _multiplier in MAP_SPECS:
        parcon[fll_name][phi_index, :] = np.where(
            keep,
            np.asarray(parcon[fll_name][phi_index, :], dtype=np.float64),
            0.0,
        )


def assign_same_shape(variable, values: np.ndarray, group_name: str, variable_name: str) -> None:
    if tuple(variable.shape) != tuple(values.shape):
        raise ValueError(
            f"{group_name}/{variable_name} shape mismatch: template={tuple(variable.shape)} generated={values.shape}"
        )
    variable[:] = values


def write_magnetic_attributes(mesh: Dataset, reference, l_ref: float, b_ref: float) -> None:
    if "magnetic_field" not in mesh.groups:
        return
    magnetic = mesh["magnetic_field"]
    magnetic.setncattr("psi_norm_fac", reference.psi_dump_norm_fac)
    magnetic.setncattr("psi_lo", reference.psi_axis / reference.psi_dump_norm_fac)
    magnetic.setncattr("psi_up", reference.psi_separatrix / reference.psi_dump_norm_fac)
    if "absB" in magnetic.variables:
        magnetic.setncattr("absB_max", float(np.max(magnetic["absB"][:])))
