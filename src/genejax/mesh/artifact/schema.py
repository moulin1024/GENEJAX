"""Base netCDF mesh schema creation."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import numpy as np
from netCDF4 import Dataset

from genejax.equilibrium import (
    NumericalEquilibriumReference,
    read_numerical_equilibrium_2d,
)
from genejax.io.params import read_run_config
from genejax.numerics.velocity_grid import build_velocity_grid

from ..topology import mesh_cart_topology


def create_base_mesh_nc(
    *,
    output_mesh_path: Path,
    equilibrium_path: Path,
    params_path: Path,
    reference: NumericalEquilibriumReference,
    flip_z: bool,
    initialize_product_arrays: bool = True,
    progress: Callable[[str], None] | None = None,
) -> dict[str, np.ndarray]:
    """Create the base NetCDF mesh file containing grids, single-layer topology, and empty field groups."""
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
        mesh.setncattr("mesh_layout", "legacy-2d")
        mesh.createDimension("dim_RZ", n_points)
        mesh.createDimension("dim_phi", n_phi)

        stage_start = perf_counter()
        create_rz_grid(mesh, topo, n_phi)
        log(f"  base mesh: RZ grid write in {perf_counter() - stage_start:.3f}s")
        stage_start = perf_counter()
        create_structured_rz_grid(mesh, topo)
        log(f"  base mesh: structured RZ grid write in {perf_counter() - stage_start:.3f}s")
        stage_start = perf_counter()
        create_phi_grid(mesh, n_phi)
        create_velocity_grids(mesh, run)
        log(f"  base mesh: phi/velocity grids write in {perf_counter() - stage_start:.3f}s")
        stage_start = perf_counter()
        create_mesh_level(mesh, topo)
        log(f"  base mesh: single-layer mesh level write in {perf_counter() - stage_start:.3f}s")
        stage_start = perf_counter()
        create_field_groups(
            mesh,
            n_phi,
            n_points,
            initialize=initialize_product_arrays,
        )
        log(f"  base mesh: field/parcon allocation in {perf_counter() - stage_start:.3f}s")
    return topo


def create_rz_grid(
    mesh: Dataset,
    topo: dict[str, np.ndarray],
    n_phi: int,
) -> None:
    """Create the ``RZ_grid`` group with compressed per-plane coordinates, indices, and masks."""
    group = mesh.createGroup("RZ_grid")
    dims = ("dim_phi", "dim_RZ")

    def write_axisymmetric(name: str, dtype: str, values: np.ndarray) -> None:
        arr = np.asarray(values)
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
    """Write a dense Cartesian view of the R-Z topology.

    The legacy ``RZ_grid`` group remains the compatibility surface for existing
    readers.  This sidecar view preserves the Cartesian structure that generated
    the point list, so matrix-free and tile kernels can operate on dense
    row/column tiles while masking the cut-cell fringe.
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
    """Create the uniform toroidal angle grid group ``phi_grid``."""
    group = mesh.createGroup("phi_grid")
    group.createVariable("phi", "f8", ("dim_phi",))[:] = 2.0 * np.pi * np.arange(n_phi, dtype=np.float64) / float(n_phi)


def create_velocity_grids(mesh: Dataset, run) -> None:
    """Create ``vp_grid`` and ``mu_grid`` groups from ``run.mesh`` velocity settings."""
    velocity = build_velocity_grid(run.mesh)
    vp_group = mesh.createGroup("vp_grid")
    vp_group.createDimension("dim_vp_grid", int(run.mesh.n_points_vp))
    vp_group.createVariable("vp", "f8", ("dim_vp_grid",))[:] = velocity.vp
    mu_group = mesh.createGroup("mu_grid")
    mu_group.createDimension("dim_mu_grid", int(run.mesh.n_points_mu))
    mu_group.createVariable("mu", "f8", ("dim_mu_grid",))[:] = velocity.mu


def create_mesh_level(mesh: Dataset, topo: dict[str, np.ndarray]) -> None:
    """Write the single finest R-Z mesh layer (``mesh_lvl_001``) without coarse GMG levels."""
    root = mesh.createGroup("multigrid")
    plane = root.createGroup("multigrid_plane001")
    level = _mesh_level_from_topology(topo)
    _write_mesh_level(plane, name="mesh_lvl_001", level=level, size_neighbor=5)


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


def _write_mesh_level(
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


def create_field_groups(
    mesh: Dataset,
    n_phi: int,
    n_points: int,
    *,
    initialize: bool = True,
) -> None:
    """Allocate the ``magnetic_field`` and ``parcon`` NetCDF groups and variables."""
    dims = ("dim_phi", "dim_RZ")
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
            variable[:] = np.zeros((n_phi, n_points), dtype=np.float64)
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
            variable[:] = np.zeros((n_phi, n_points), dtype=np.float64)
    for name in ("parcon_positive1", "parcon_positive2", "parcon_negative1", "parcon_negative2"):
        variable = parcon.createVariable(name, "i4", dims, fill_value=False)
        if initialize:
            variable[:] = np.zeros((n_phi, n_points), dtype=np.int32)
