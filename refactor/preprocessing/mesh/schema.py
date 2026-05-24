"""Base netCDF mesh schema creation."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
from netCDF4 import Dataset

from refactor.preprocessing.equilibrium import (
    NumericalEquilibriumReference,
    read_numerical_equilibrium_2d,
)
from refactor.runtime.config import read_run_config

from .topology import mesh_cart_topology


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
        create_phi_grid(mesh, n_phi)
        create_velocity_grids(mesh, run)
        log(f"  base mesh: phi/velocity grids write in {perf_counter() - stage_start:.3f}s")
        stage_start = perf_counter()
        create_multigrid_level(mesh, topo)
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


def create_phi_grid(mesh: Dataset, n_phi: int) -> None:
    group = mesh.createGroup("phi_grid")
    group.createVariable("phi", "f8", ("dim_phi",))[:] = 2.0 * np.pi * np.arange(n_phi, dtype=np.float64) / float(n_phi)


def create_velocity_grids(mesh: Dataset, run) -> None:
    vp_group = mesh.createGroup("vp_grid")
    vp_group.createDimension("dim_vp_grid", int(run.mesh.n_points_vp))
    vp_group.createVariable("vp", "f8", ("dim_vp_grid",))[:] = np.linspace(
        -float(run.mesh.length_vp),
        float(run.mesh.length_vp),
        int(run.mesh.n_points_vp),
    )
    mu_group = mesh.createGroup("mu_grid")
    mu_group.createDimension("dim_mu_grid", int(run.mesh.n_points_mu))
    mu_group.createVariable("mu", "f8", ("dim_mu_grid",))[:] = np.linspace(
        0.0,
        float(run.mesh.length_mu),
        int(run.mesh.n_points_mu),
    )


def create_multigrid_level(mesh: Dataset, topo: dict[str, np.ndarray]) -> None:
    root = mesh.createGroup("multigrid")
    plane = root.createGroup("multigrid_plane001")
    level = plane.createGroup("mesh_lvl_001")
    level.createDimension("n_points", int(topo["r"].size))
    level.createDimension("n_points_inner", int(topo["inner_indices"].size))
    level.createDimension("n_points_boundary", int(topo["boundary_indices"].size))
    level.createDimension("n_points_ghost", int(topo["ghost_indices"].size))
    level.createDimension("size_neighbor", 5)
    level.createVariable("cart_i", "i4", ("n_points",))[:] = topo["cart_i"]
    level.createVariable("cart_j", "i4", ("n_points",))[:] = topo["cart_j"]
    level.createVariable("pinfo", "i4", ("n_points",))[:] = topo["pinfo"]
    level.createVariable("district", "i4", ("n_points",))[:] = topo["district"]
    level.createVariable("inner_indices", "i4", ("n_points_inner",))[:] = topo["inner_indices"]
    level.createVariable("boundary_indices", "i4", ("n_points_boundary",))[:] = topo["boundary_indices"]
    level.createVariable("ghost_indices", "i4", ("n_points_ghost",))[:] = topo["ghost_indices"]
    level.createVariable("index_neighbor", "i4", ("n_points", "size_neighbor", "size_neighbor"))[:] = topo["index_neighbor"]
    level.createVariable("redblack_indices", "i4", ("n_points",))[:] = topo["redblack_indices"]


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
