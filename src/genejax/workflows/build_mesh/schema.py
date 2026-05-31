"""Base netCDF mesh schema creation."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
from netCDF4 import Dataset

from genejax.equilibrium import (
    NumericalEquilibriumReference,
    read_numerical_equilibrium_2d,
)
from genejax.io.params import read_run_config
from genejax.numerics.velocity_grid import build_velocity_grid

from .topology import cart_index_neighbor, mesh_cart_topology, redblack_indices_for_topology


def create_base_mesh_nc(
    *,
    output_mesh_path: Path,
    equilibrium_path: Path,
    params_path: Path,
    reference: NumericalEquilibriumReference,
    flip_z: bool,
    initialize_product_arrays: bool = True,
    compressed_axisymmetric: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, np.ndarray]:
    log = progress if progress is not None else (lambda _message: None)
    stage_start = perf_counter()
    run = read_run_config(params_path)
    eq = read_numerical_equilibrium_2d(equilibrium_path)
    log(f"  base mesh: read config/equilibrium in {perf_counter() - stage_start:.3f}s")
    stage_start = perf_counter()
    topo = mesh_cart_topology(
        reference=reference,
        grid_limits=eq.grid_limits,
        params_path=params_path,
        spacing=float(run.mesh.spacing_rz),
        flip_z=flip_z,
    )
    log(f"  base mesh: topology in {perf_counter() - stage_start:.3f}s")
    timings = topo.get("timings")
    if isinstance(timings, dict):
        for name, seconds in timings.items():
            log(f"    topology:{name}: {float(seconds):.3f}s")
    n_phi = int(run.mesh.n_points_phi)
    n_points = int(topo["r"].size)

    with Dataset(output_mesh_path, "w") as mesh:
        mesh.set_fill_off()
        mesh.setncattr("mesh_layout", "axisymmetric-compressed" if compressed_axisymmetric else "legacy-2d")
        mesh.createDimension("dim_RZ", n_points)
        mesh.createDimension("dim_phi", n_phi)

        stage_start = perf_counter()
        create_rz_grid(mesh, topo, n_phi, compressed_axisymmetric=compressed_axisymmetric)
        log(f"  base mesh: RZ grid write in {perf_counter() - stage_start:.3f}s")
        stage_start = perf_counter()
        create_structured_rz_grid(mesh, topo)
        log(f"  base mesh: structured RZ grid write in {perf_counter() - stage_start:.3f}s")
        stage_start = perf_counter()
        create_phi_grid(mesh, n_phi)
        create_velocity_grids(mesh, run)
        log(f"  base mesh: phi/velocity grids write in {perf_counter() - stage_start:.3f}s")
        stage_start = perf_counter()
        create_multigrid_level(mesh, topo, n_levels=int(run.mesh.n_levels))
        log(f"  base mesh: multigrid write in {perf_counter() - stage_start:.3f}s")
        stage_start = perf_counter()
        create_field_groups(
            mesh,
            n_phi,
            n_points,
            initialize=initialize_product_arrays,
            compressed_axisymmetric=compressed_axisymmetric,
        )
        log(f"  base mesh: field/parcon allocation in {perf_counter() - stage_start:.3f}s")
    return topo


def create_rz_grid(
    mesh: Dataset,
    topo: dict[str, np.ndarray],
    n_phi: int,
    *,
    compressed_axisymmetric: bool = False,
) -> None:
    group = mesh.createGroup("RZ_grid")
    dims = ("dim_RZ",) if compressed_axisymmetric else ("dim_phi", "dim_RZ")

    def write_axisymmetric(name: str, dtype: str, values: np.ndarray) -> None:
        arr = np.asarray(values)
        if compressed_axisymmetric:
            group.createVariable(name, dtype, dims)[:] = arr
        else:
            group.createVariable(name, dtype, dims)[:] = np.broadcast_to(arr, (n_phi, arr.size))

    for name in ("not_ghost", "not_filler"):
        write_axisymmetric(name, "f8", topo[name])
    write_axisymmetric("buf_zone", "i4", topo["buf_zone"])
    write_axisymmetric("R", "f8", topo["r"])
    write_axisymmetric("Z", "f8", topo["z"])
    write_axisymmetric("RZw", "f8", np.ones(topo["r"].size, dtype=np.float64))
    write_axisymmetric("x_ind", "i4", topo["cart_i"])
    write_axisymmetric("z_ind", "i4", topo["cart_j"])
    write_axisymmetric("RZ_ind", "i4", np.arange(1, topo["r"].size + 1, dtype=np.int32))
    write_axisymmetric("jacobian", "f8", topo["r"])


def create_structured_rz_grid(mesh: Dataset, topo: dict[str, np.ndarray]) -> None:
    """Write a dense Cartesian view of the compressed R-Z topology.

    The legacy ``RZ_grid`` group remains the compatibility surface for existing
    readers.  This sidecar view preserves the Cartesian structure that generated
    the compressed point list, so future matrix-free field kernels can operate on
    dense row/column tiles and reserve sparse handling for the cut-cell fringe.
    """

    cart_i = np.asarray(topo["cart_i"], dtype=np.int32)
    cart_j = np.asarray(topo["cart_j"], dtype=np.int32)
    if cart_i.size == 0:
        raise ValueError("structured RZ grid requires at least one topology point")

    i_min = int(cart_i.min())
    i_max = int(cart_i.max())
    j_min = int(cart_j.min())
    j_max = int(cart_j.max())
    n_i = i_max - i_min + 1
    n_j = j_max - j_min + 1
    local_i = cart_i.astype(np.int64) - i_min
    local_j = cart_j.astype(np.int64) - j_min

    shape = (n_i, n_j)
    point_index0 = np.full(shape, -1, dtype=np.int32)
    point_index = np.zeros(shape, dtype=np.int32)
    point_index0[local_i, local_j] = np.arange(cart_i.size, dtype=np.int32)
    point_index[local_i, local_j] = np.arange(1, cart_i.size + 1, dtype=np.int32)

    active_mask = point_index0 >= 0
    pinfo_dense = np.zeros(shape, dtype=np.int32)
    district_dense = np.zeros(shape, dtype=np.int32)
    not_ghost_dense = np.zeros(shape, dtype=np.float64)
    not_filler_dense = np.zeros(shape, dtype=np.float64)
    buf_zone_dense = np.zeros(shape, dtype=np.int32)
    r_dense = np.full(shape, np.nan, dtype=np.float64)
    z_dense = np.full(shape, np.nan, dtype=np.float64)
    jacobian_dense = np.full(shape, np.nan, dtype=np.float64)
    rzw_dense = np.zeros(shape, dtype=np.float64)

    pinfo_dense[local_i, local_j] = np.asarray(topo["pinfo"], dtype=np.int32)
    district_dense[local_i, local_j] = np.asarray(topo["district"], dtype=np.int32)
    not_ghost_dense[local_i, local_j] = np.asarray(topo["not_ghost"], dtype=np.float64)
    not_filler_dense[local_i, local_j] = np.asarray(topo["not_filler"], dtype=np.float64)
    buf_zone_dense[local_i, local_j] = np.asarray(topo["buf_zone"], dtype=np.int32)
    r_dense[local_i, local_j] = np.asarray(topo["r"], dtype=np.float64)
    z_dense[local_i, local_j] = np.asarray(topo["z"], dtype=np.float64)
    jacobian_dense[local_i, local_j] = np.asarray(topo["r"], dtype=np.float64)
    rzw_dense[local_i, local_j] = 1.0

    spacing = float(np.asarray(topo["spacing"], dtype=np.float64))
    xmin = float(np.asarray(topo["xmin"], dtype=np.float64))
    ymin = float(np.asarray(topo["ymin"], dtype=np.float64))
    axis_i = np.arange(i_min, i_max + 1, dtype=np.int32)
    axis_j = np.arange(j_min, j_max + 1, dtype=np.int32)

    group = mesh.createGroup("RZ_grid_structured")
    group.setncattr("schema", "genejax.workflows.build_mesh.structured_rz.v1")
    group.setncattr("indexing", "ij")
    group.setncattr("inactive_point_index0", -1)
    group.setncattr("inactive_point_index", 0)
    group.createDimension("dim_cart_i", n_i)
    group.createDimension("dim_cart_j", n_j)
    dims = ("dim_cart_i", "dim_cart_j")

    group.createVariable("cart_i", "i4", ("dim_cart_i",))[:] = axis_i
    group.createVariable("cart_j", "i4", ("dim_cart_j",))[:] = axis_j
    group.createVariable("R_axis", "f8", ("dim_cart_i",))[:] = xmin + (axis_i.astype(np.float64) - 1.0) * spacing
    group.createVariable("Z_axis", "f8", ("dim_cart_j",))[:] = ymin + (axis_j.astype(np.float64) - 1.0) * spacing
    group.createVariable("spacing", "f8")[...] = np.asarray(spacing, dtype=np.float64)
    group.createVariable("xmin", "f8")[...] = np.asarray(xmin, dtype=np.float64)
    group.createVariable("ymin", "f8")[...] = np.asarray(ymin, dtype=np.float64)
    group.createVariable("i_min", "i4")[...] = np.asarray(i_min, dtype=np.int32)
    group.createVariable("j_min", "i4")[...] = np.asarray(j_min, dtype=np.int32)

    group.createVariable("point_index0", "i4", dims)[:] = point_index0
    group.createVariable("point_index", "i4", dims)[:] = point_index
    group.createVariable("active_mask", "i1", dims)[:] = active_mask.astype(np.int8)
    group.createVariable("inner_mask", "i1", dims)[:] = (pinfo_dense == 1).astype(np.int8)
    group.createVariable("boundary_mask", "i1", dims)[:] = (pinfo_dense == 2).astype(np.int8)
    group.createVariable("ghost_mask", "i1", dims)[:] = (pinfo_dense == 3).astype(np.int8)
    group.createVariable("pinfo", "i4", dims)[:] = pinfo_dense
    group.createVariable("district", "i4", dims)[:] = district_dense
    group.createVariable("not_ghost", "f8", dims)[:] = not_ghost_dense
    group.createVariable("not_filler", "f8", dims)[:] = not_filler_dense
    group.createVariable("buf_zone", "i4", dims)[:] = buf_zone_dense
    group.createVariable("R", "f8", dims)[:] = r_dense
    group.createVariable("Z", "f8", dims)[:] = z_dense
    group.createVariable("RZw", "f8", dims)[:] = rzw_dense
    group.createVariable("jacobian", "f8", dims)[:] = jacobian_dense


def create_phi_grid(mesh: Dataset, n_phi: int) -> None:
    group = mesh.createGroup("phi_grid")
    group.createVariable("phi", "f8", ("dim_phi",))[:] = 2.0 * np.pi * np.arange(n_phi, dtype=np.float64) / float(n_phi)


def create_velocity_grids(mesh: Dataset, run) -> None:
    velocity = build_velocity_grid(run.mesh)
    vp_group = mesh.createGroup("vp_grid")
    vp_group.createDimension("dim_vp_grid", int(run.mesh.n_points_vp))
    vp_group.createVariable("vp", "f8", ("dim_vp_grid",))[:] = velocity.vp
    mu_group = mesh.createGroup("mu_grid")
    mu_group.createDimension("dim_mu_grid", int(run.mesh.n_points_mu))
    mu_group.createVariable("mu", "f8", ("dim_mu_grid",))[:] = velocity.mu


def create_multigrid_level(mesh: Dataset, topo: dict[str, np.ndarray], *, n_levels: int = 1) -> None:
    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels}")
    root = mesh.createGroup("multigrid")
    plane = root.createGroup("multigrid_plane001")
    structured_root = mesh.createGroup("multigrid_structured")
    structured_root.setncattr("schema", "genejax.workflows.build_mesh.structured_multigrid.v1")
    structured_root.setncattr("legacy_source", "multigrid/multigrid_plane001")
    structured_plane = structured_root.createGroup("multigrid_plane001")
    current = _mesh_level_from_topology(topo)
    base_spacing = float(np.asarray(topo["spacing"], dtype=np.float64))
    for level_index in range(n_levels):
        level_number = level_index + 1
        level_spacing = base_spacing * (2.0**level_index)
        _write_multigrid_mesh_level(
            plane,
            name=f"mesh_lvl_{level_number:03d}",
            level=current,
            size_neighbor=5 if level_number == 1 else 3,
        )
        _write_structured_multigrid_mesh_level(
            structured_plane,
            name=f"mesh_lvl_{level_number:03d}",
            level=current,
            spacing=level_spacing,
        )
        if level_index == n_levels - 1:
            break
        transfer = _coarsen_multigrid_level(current)
        _write_csr_group(
            plane,
            name=f"restriction_lvl_{level_number:03d}_to_{level_number + 1:03d}",
            csr=transfer["restriction"],
        )
        _write_csr_group(
            plane,
            name=f"restriction_inner_lvl_{level_number:03d}_to_{level_number + 1:03d}",
            csr=transfer["restriction_inner"],
        )
        _write_csr_group(
            plane,
            name=f"prolongation_lvl_{level_number + 1:03d}_to_{level_number:03d}",
            csr=transfer["prolongation"],
        )
        _write_structured_multigrid_transfer(
            structured_plane,
            name=f"transfer_lvl_{level_number:03d}_to_{level_number + 1:03d}",
            fine_level=current,
            coarse_level=transfer["coarse"],
            transfer=transfer,
            fine_level_number=level_number,
            coarse_level_number=level_number + 1,
        )
        current = transfer["coarse"]


def _mesh_level_from_topology(topo: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {
        "cart_i": np.asarray(topo["cart_i"], dtype=np.int32),
        "cart_j": np.asarray(topo["cart_j"], dtype=np.int32),
        "pinfo": np.asarray(topo["pinfo"], dtype=np.int32),
        "district": np.asarray(topo["district"], dtype=np.int32),
        "inner_indices": np.asarray(topo["inner_indices"], dtype=np.int32),
        "boundary_indices": np.asarray(topo["boundary_indices"], dtype=np.int32),
        "ghost_indices": np.asarray(topo["ghost_indices"], dtype=np.int32),
        "index_neighbor": np.asarray(topo["index_neighbor"], dtype=np.int32),
        "redblack_indices": np.asarray(topo["redblack_indices"], dtype=np.int32),
    }


def _write_multigrid_mesh_level(
    plane,
    *,
    name: str,
    level: dict[str, np.ndarray],
    size_neighbor: int,
) -> None:
    group = plane.createGroup(name)
    group.createDimension("n_points", int(level["cart_i"].size))
    group.createDimension("n_points_inner", int(level["inner_indices"].size))
    group.createDimension("n_points_boundary", int(level["boundary_indices"].size))
    group.createDimension("n_points_ghost", int(level["ghost_indices"].size))
    group.createDimension("size_neighbor", int(size_neighbor))
    group.createVariable("cart_i", "i4", ("n_points",))[:] = level["cart_i"]
    group.createVariable("cart_j", "i4", ("n_points",))[:] = level["cart_j"]
    group.createVariable("pinfo", "i4", ("n_points",))[:] = level["pinfo"]
    group.createVariable("district", "i4", ("n_points",))[:] = level["district"]
    group.createVariable("inner_indices", "i4", ("n_points_inner",))[:] = level["inner_indices"]
    group.createVariable("boundary_indices", "i4", ("n_points_boundary",))[:] = level["boundary_indices"]
    group.createVariable("ghost_indices", "i4", ("n_points_ghost",))[:] = level["ghost_indices"]
    group.createVariable("index_neighbor", "i4", ("n_points", "size_neighbor", "size_neighbor"))[:] = level[
        "index_neighbor"
    ]
    group.createVariable("redblack_indices", "i4", ("n_points",))[:] = level["redblack_indices"]


def _write_structured_multigrid_mesh_level(
    plane,
    *,
    name: str,
    level: dict[str, np.ndarray],
    spacing: float,
) -> None:
    cart_i = np.asarray(level["cart_i"], dtype=np.int32)
    cart_j = np.asarray(level["cart_j"], dtype=np.int32)
    pinfo = np.asarray(level["pinfo"], dtype=np.int32)
    district = np.asarray(level["district"], dtype=np.int32)
    if cart_i.size == 0:
        raise ValueError(f"structured multigrid level {name} has no points")

    i_min = int(cart_i.min())
    i_max = int(cart_i.max())
    j_min = int(cart_j.min())
    j_max = int(cart_j.max())
    n_i = i_max - i_min + 1
    n_j = j_max - j_min + 1
    local_i = cart_i.astype(np.int64) - i_min
    local_j = cart_j.astype(np.int64) - j_min
    shape = (n_i, n_j)

    point_index0 = np.full(shape, -1, dtype=np.int32)
    point_index = np.zeros(shape, dtype=np.int32)
    pinfo_dense = np.zeros(shape, dtype=np.int32)
    district_dense = np.zeros(shape, dtype=np.int32)
    redblack_rank0 = np.full(shape, -1, dtype=np.int32)
    point_index0[local_i, local_j] = np.arange(cart_i.size, dtype=np.int32)
    point_index[local_i, local_j] = np.arange(1, cart_i.size + 1, dtype=np.int32)
    pinfo_dense[local_i, local_j] = pinfo
    district_dense[local_i, local_j] = district
    redblack0 = np.asarray(level["redblack_indices"], dtype=np.int32) - 1
    redblack_rank = np.empty((redblack0.size,), dtype=np.int32)
    redblack_rank[redblack0] = np.arange(redblack0.size, dtype=np.int32)
    redblack_rank0[local_i, local_j] = redblack_rank

    group = plane.createGroup(name)
    group.setncattr("schema", "genejax.workflows.build_mesh.structured_multigrid_level.v1")
    group.setncattr("indexing", "ij")
    group.setncattr("inactive_point_index0", -1)
    group.setncattr("inactive_point_index", 0)
    group.createDimension("dim_cart_i", n_i)
    group.createDimension("dim_cart_j", n_j)
    dims = ("dim_cart_i", "dim_cart_j")
    axis_i = np.arange(i_min, i_max + 1, dtype=np.int32)
    axis_j = np.arange(j_min, j_max + 1, dtype=np.int32)
    group.createVariable("cart_i", "i4", ("dim_cart_i",))[:] = axis_i
    group.createVariable("cart_j", "i4", ("dim_cart_j",))[:] = axis_j
    group.createVariable("spacing", "f8")[...] = np.asarray(float(spacing), dtype=np.float64)
    group.createVariable("i_min", "i4")[...] = np.asarray(i_min, dtype=np.int32)
    group.createVariable("j_min", "i4")[...] = np.asarray(j_min, dtype=np.int32)
    group.createVariable("n_points", "i4")[...] = np.asarray(cart_i.size, dtype=np.int32)
    group.createVariable("point_index0", "i4", dims)[:] = point_index0
    group.createVariable("point_index", "i4", dims)[:] = point_index
    group.createVariable("active_mask", "i1", dims)[:] = (point_index0 >= 0).astype(np.int8)
    group.createVariable("inner_mask", "i1", dims)[:] = (pinfo_dense == 1).astype(np.int8)
    group.createVariable("boundary_mask", "i1", dims)[:] = (pinfo_dense == 2).astype(np.int8)
    group.createVariable("ghost_mask", "i1", dims)[:] = (pinfo_dense == 3).astype(np.int8)
    group.createVariable("pinfo", "i4", dims)[:] = pinfo_dense
    group.createVariable("district", "i4", dims)[:] = district_dense
    group.createVariable("redblack_rank0", "i4", dims)[:] = redblack_rank0


def _write_structured_multigrid_transfer(
    plane,
    *,
    name: str,
    fine_level: dict[str, np.ndarray],
    coarse_level: dict[str, np.ndarray],
    transfer: dict[str, object],
    fine_level_number: int,
    coarse_level_number: int,
) -> None:
    fine_i = np.asarray(fine_level["cart_i"], dtype=np.int32)
    fine_j = np.asarray(fine_level["cart_j"], dtype=np.int32)
    coarse_i = np.asarray(coarse_level["cart_i"], dtype=np.int32)
    coarse_j = np.asarray(coarse_level["cart_j"], dtype=np.int32)
    fine_to_coarse = np.asarray(transfer["fine_to_coarse"], dtype=np.int32)
    counts = np.asarray(transfer["coarse_child_counts"], dtype=np.int32)
    if fine_i.size != fine_to_coarse.size:
        raise ValueError(f"structured transfer {name} has inconsistent fine point count")

    fine_i_min = int(fine_i.min())
    fine_j_min = int(fine_j.min())
    fine_shape = (int(fine_i.max()) - fine_i_min + 1, int(fine_j.max()) - fine_j_min + 1)
    fine_local_i = fine_i.astype(np.int64) - fine_i_min
    fine_local_j = fine_j.astype(np.int64) - fine_j_min

    coarse_i_min = int(coarse_i.min())
    coarse_j_min = int(coarse_j.min())
    coarse_shape = (int(coarse_i.max()) - coarse_i_min + 1, int(coarse_j.max()) - coarse_j_min + 1)
    coarse_local_i = coarse_i.astype(np.int64) - coarse_i_min
    coarse_local_j = coarse_j.astype(np.int64) - coarse_j_min

    parent_index0 = np.full(fine_shape, -1, dtype=np.int32)
    restriction_weight = np.zeros(fine_shape, dtype=np.float64)
    parent_index0[fine_local_i, fine_local_j] = fine_to_coarse
    restriction_weight[fine_local_i, fine_local_j] = 1.0 / counts[fine_to_coarse].astype(np.float64)

    child_count = np.zeros(coarse_shape, dtype=np.int32)
    child_count[coarse_local_i, coarse_local_j] = counts

    group = plane.createGroup(name)
    group.setncattr("schema", "genejax.workflows.build_mesh.structured_multigrid_transfer.v1")
    group.setncattr("fine_level", int(fine_level_number))
    group.setncattr("coarse_level", int(coarse_level_number))
    group.setncattr("kind", "cell_average_parent_child")
    group.setncattr("correction_nnz", 0)
    group.createDimension("fine_cart_i", fine_shape[0])
    group.createDimension("fine_cart_j", fine_shape[1])
    group.createDimension("coarse_cart_i", coarse_shape[0])
    group.createDimension("coarse_cart_j", coarse_shape[1])
    group.createVariable("fine_i_min", "i4")[...] = np.asarray(fine_i_min, dtype=np.int32)
    group.createVariable("fine_j_min", "i4")[...] = np.asarray(fine_j_min, dtype=np.int32)
    group.createVariable("coarse_i_min", "i4")[...] = np.asarray(coarse_i_min, dtype=np.int32)
    group.createVariable("coarse_j_min", "i4")[...] = np.asarray(coarse_j_min, dtype=np.int32)
    group.createVariable("ratio_i", "i4")[...] = np.asarray(2, dtype=np.int32)
    group.createVariable("ratio_j", "i4")[...] = np.asarray(2, dtype=np.int32)
    group.createVariable("parent_index0", "i4", ("fine_cart_i", "fine_cart_j"))[:] = parent_index0
    group.createVariable("restriction_weight", "f8", ("fine_cart_i", "fine_cart_j"))[:] = restriction_weight
    group.createVariable("coarse_child_count", "i4", ("coarse_cart_i", "coarse_cart_j"))[:] = child_count


def _coarsen_multigrid_level(level: dict[str, np.ndarray]) -> dict[str, object]:
    cart_i = np.asarray(level["cart_i"], dtype=np.int32)
    cart_j = np.asarray(level["cart_j"], dtype=np.int32)
    pinfo = np.asarray(level["pinfo"], dtype=np.int32)
    district = np.asarray(level["district"], dtype=np.int32)

    coarse_i = np.floor_divide(cart_i - int(cart_i.min()), 2).astype(np.int32)
    coarse_j = np.floor_divide(cart_j - int(cart_j.min()), 2).astype(np.int32)
    cells = np.stack((coarse_i, coarse_j), axis=1)
    unique_cells, fine_to_coarse = np.unique(cells, axis=0, return_inverse=True)
    n_coarse = int(unique_cells.shape[0])

    counts = np.bincount(fine_to_coarse, minlength=n_coarse).astype(np.float64)
    has_inner = np.bincount(fine_to_coarse, weights=(pinfo == 1), minlength=n_coarse) > 0
    has_boundary = np.bincount(fine_to_coarse, weights=(pinfo == 2), minlength=n_coarse) > 0
    has_ghost = np.bincount(fine_to_coarse, weights=(pinfo == 3), minlength=n_coarse) > 0
    coarse_pinfo = np.where(has_boundary, 2, np.where(has_inner, 1, np.where(has_ghost, 3, 3))).astype(np.int32)
    coarse_district = _coarse_district(fine_to_coarse, pinfo, district, coarse_pinfo, n_coarse)
    coarse_cart_i = (unique_cells[:, 0] + 1).astype(np.int32)
    coarse_cart_j = (unique_cells[:, 1] + 1).astype(np.int32)
    coarse_inner = (np.flatnonzero(coarse_pinfo == 1) + 1).astype(np.int32)
    coarse_boundary = (np.flatnonzero(coarse_pinfo == 2) + 1).astype(np.int32)
    coarse_ghost = (np.flatnonzero(coarse_pinfo == 3) + 1).astype(np.int32)
    coarse = {
        "cart_i": coarse_cart_i,
        "cart_j": coarse_cart_j,
        "pinfo": coarse_pinfo,
        "district": coarse_district,
        "inner_indices": coarse_inner,
        "boundary_indices": coarse_boundary,
        "ghost_indices": coarse_ghost,
        "index_neighbor": cart_index_neighbor(coarse_cart_i, coarse_cart_j, size_neighbor=1),
        "redblack_indices": redblack_indices_for_topology(coarse_cart_i, coarse_cart_j, coarse_pinfo),
    }

    fine_inner0 = np.flatnonzero(pinfo == 1).astype(np.int32)
    fine_inner_rank = np.full((cart_i.size,), -1, dtype=np.int32)
    fine_inner_rank[fine_inner0] = np.arange(fine_inner0.size, dtype=np.int32)
    coarse_inner0 = np.flatnonzero(coarse_pinfo == 1).astype(np.int32)
    coarse_inner_rank = np.full((n_coarse,), -1, dtype=np.int32)
    coarse_inner_rank[coarse_inner0] = np.arange(coarse_inner0.size, dtype=np.int32)
    mapped_coarse = fine_to_coarse[fine_inner0]
    keep_inner = coarse_inner_rank[mapped_coarse] >= 0
    inner_counts = np.bincount(mapped_coarse[keep_inner], minlength=n_coarse).astype(np.float64)
    inner_rows = coarse_inner_rank[mapped_coarse[keep_inner]]
    inner_cols = fine_inner_rank[fine_inner0[keep_inner]]
    inner_vals = 1.0 / inner_counts[mapped_coarse[keep_inner]]

    return {
        "coarse": coarse,
        "fine_to_coarse": fine_to_coarse.astype(np.int32),
        "coarse_child_counts": counts.astype(np.int32),
        "restriction": _csr_from_entries(
            n_rows=n_coarse,
            rows=fine_to_coarse.astype(np.int32),
            cols=np.arange(cart_i.size, dtype=np.int32),
            vals=(1.0 / counts[fine_to_coarse]).astype(np.float64),
        ),
        "restriction_inner": _csr_from_entries(
            n_rows=coarse_inner0.size,
            rows=inner_rows.astype(np.int32),
            cols=inner_cols.astype(np.int32),
            vals=inner_vals.astype(np.float64),
        ),
        "prolongation": _csr_from_entries(
            n_rows=cart_i.size,
            rows=np.arange(cart_i.size, dtype=np.int32),
            cols=fine_to_coarse.astype(np.int32),
            vals=np.ones(cart_i.size, dtype=np.float64),
        ),
    }


def _coarse_district(
    fine_to_coarse: np.ndarray,
    pinfo: np.ndarray,
    district: np.ndarray,
    coarse_pinfo: np.ndarray,
    n_coarse: int,
) -> np.ndarray:
    out = np.zeros((n_coarse,), dtype=np.int32)
    for coarse_index in range(n_coarse):
        mask = fine_to_coarse == coarse_index
        preferred = district[mask & (pinfo == int(coarse_pinfo[coarse_index]))]
        if preferred.size:
            out[coarse_index] = int(preferred[0])
        else:
            out[coarse_index] = int(district[mask][0])
    return out


def _csr_from_entries(
    *,
    n_rows: int,
    rows: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
) -> dict[str, np.ndarray]:
    order = np.lexsort((cols, rows))
    sorted_rows = np.asarray(rows, dtype=np.int32)[order]
    sorted_cols = np.asarray(cols, dtype=np.int32)[order]
    sorted_vals = np.asarray(vals, dtype=np.float64)[order]
    counts = np.bincount(sorted_rows, minlength=int(n_rows)).astype(np.int32)
    indptr0 = np.empty(int(n_rows) + 1, dtype=np.int32)
    indptr0[0] = 0
    np.cumsum(counts, out=indptr0[1:])
    return {
        "i": indptr0 + 1,
        "j": sorted_cols.astype(np.int32) + 1,
        "val": sorted_vals,
    }


def _write_csr_group(plane, *, name: str, csr: dict[str, np.ndarray]) -> None:
    group = plane.createGroup(name)
    group.createDimension("dimi", int(csr["i"].size))
    group.createDimension("nnz", int(csr["j"].size))
    group.createVariable("i", "i4", ("dimi",))[:] = csr["i"]
    group.createVariable("j", "i4", ("nnz",))[:] = csr["j"]
    group.createVariable("val", "f8", ("nnz",))[:] = csr["val"]


def create_field_groups(
    mesh: Dataset,
    n_phi: int,
    n_points: int,
    *,
    initialize: bool = True,
    compressed_axisymmetric: bool = False,
) -> None:
    dims = ("dim_RZ",) if compressed_axisymmetric else ("dim_phi", "dim_RZ")
    magnetic = mesh.createGroup("magnetic_field")
    for name in (
        "absB",
        "normb_R",
        "normb_Z",
        "normb_tor",
        "curl_normb_y",
        "dgyxdy_over_g",
        "dgyzdy_over_g",
        "dgyxdz_over_g",
        "dgyzdx_over_g",
        "inv_g",
        "dabsBdx",
        "dabsBdz",
        "dabsBdy",
        "rho",
        "theta",
        "psi",
    ):
        variable = magnetic.createVariable(name, "f8", dims, fill_value=False)
        if initialize:
            shape = (n_points,) if compressed_axisymmetric else (n_phi, n_points)
            variable[:] = np.zeros(shape, dtype=np.float64)
    parcon = mesh.createGroup("parcon")
    for name in (
        "not_in_target",
        "maps_on_mesh",
        "fll_positive1",
        "fll_positive2",
        "fll_negative1",
        "fll_negative2",
    ):
        variable = parcon.createVariable(name, "f8", dims, fill_value=False)
        if initialize:
            shape = (n_points,) if compressed_axisymmetric else (n_phi, n_points)
            variable[:] = np.zeros(shape, dtype=np.float64)
    for name in ("parcon_positive1", "parcon_positive2", "parcon_negative1", "parcon_negative2"):
        variable = parcon.createVariable(name, "i4", dims, fill_value=False)
        if initialize:
            shape = (n_points,) if compressed_axisymmetric else (n_phi, n_points)
            variable[:] = np.zeros(shape, dtype=np.int32)
