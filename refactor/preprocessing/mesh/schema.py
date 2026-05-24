"""Base netCDF mesh schema creation."""

from __future__ import annotations

from pathlib import Path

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
) -> None:
    run = read_run_config(params_path)
    eq = read_numerical_equilibrium_2d(equilibrium_path)
    topo = mesh_cart_topology(
        reference=reference,
        grid_limits=eq.grid_limits,
        params_path=params_path,
        spacing=float(run.mesh.spacing_rz),
        flip_z=flip_z,
    )
    n_phi = int(run.mesh.n_points_phi)
    n_points = int(topo["r"].size)

    with Dataset(output_mesh_path, "w") as mesh:
        mesh.createDimension("dim_RZ", n_points)
        mesh.createDimension("dim_phi", n_phi)

        create_rz_grid(mesh, topo, n_phi)
        create_phi_grid(mesh, n_phi)
        create_velocity_grids(mesh, run)
        create_multigrid_level(mesh, topo)
        create_field_groups(mesh, n_phi, n_points)


def create_rz_grid(mesh: Dataset, topo: dict[str, np.ndarray], n_phi: int) -> None:
    group = mesh.createGroup("RZ_grid")
    dims = ("dim_phi", "dim_RZ")
    for name in ("not_ghost", "not_filler"):
        group.createVariable(name, "f8", dims)[:] = np.broadcast_to(topo[name], (n_phi, topo[name].size))
    group.createVariable("buf_zone", "i4", dims)[:] = np.broadcast_to(topo["buf_zone"], (n_phi, topo["buf_zone"].size))
    group.createVariable("R", "f8", dims)[:] = np.broadcast_to(topo["r"], (n_phi, topo["r"].size))
    group.createVariable("Z", "f8", dims)[:] = np.broadcast_to(topo["z"], (n_phi, topo["z"].size))
    group.createVariable("RZw", "f8", dims)[:] = np.ones((n_phi, topo["r"].size), dtype=np.float64)
    group.createVariable("x_ind", "i4", dims)[:] = np.broadcast_to(topo["cart_i"], (n_phi, topo["r"].size))
    group.createVariable("z_ind", "i4", dims)[:] = np.broadcast_to(topo["cart_j"], (n_phi, topo["r"].size))
    group.createVariable("RZ_ind", "i4", dims)[:] = np.broadcast_to(
        np.arange(1, topo["r"].size + 1, dtype=np.int32),
        (n_phi, topo["r"].size),
    )
    group.createVariable("jacobian", "f8", dims)[:] = np.broadcast_to(topo["r"], (n_phi, topo["r"].size))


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


def create_field_groups(mesh: Dataset, n_phi: int, n_points: int) -> None:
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
        magnetic.createVariable(name, "f8", dims)[:] = np.zeros((n_phi, n_points), dtype=np.float64)
    parcon = mesh.createGroup("parcon")
    for name in (
        "not_in_target",
        "maps_on_mesh",
        "fll_positive1",
        "fll_positive2",
        "fll_negative1",
        "fll_negative2",
    ):
        parcon.createVariable(name, "f8", dims)[:] = np.zeros((n_phi, n_points), dtype=np.float64)
    for name in ("parcon_positive1", "parcon_positive2", "parcon_negative1", "parcon_negative2"):
        parcon.createVariable(name, "i4", dims)[:] = np.zeros((n_phi, n_points), dtype=np.int32)
