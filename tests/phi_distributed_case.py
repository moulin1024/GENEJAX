"""Small production toroidal mesh with nonzero dynamics for distributed gates."""

import numpy as np
from netCDF4 import Dataset

from test_run_workflow import _write_case


def write_phi_case(root, *, n_phi=9, n_mu=3, n_vp=8):
    params = _write_case(root, n_timesteps=2, n_phi=n_phi, n_mu=n_mu, n_vp=n_vp, deterministic_noise=True)
    text = params.read_text().replace("dt = 0.001", "dt = 0.00001").replace("0.0005486", "1.0")
    text = text.replace("n_levels = 1", "n_levels = 2\n  spacing_RZ = 1.0")
    text += """
&params_gyrokinetic_system
 with_em_flutter=.true.
 with_bpar=.true.
 with_nlin_polarization=.true.
/
&params_numerical_scheme
 hyp_y=0.001
 hyp_vp=0.001
/
&params_collisions
 coll_type='bgk'
 relx_type='em'
 dens_floor=1.e-12
 temp_floor=1.e-12
/
"""
    params.write_text(text)
    with Dataset(root / "mesh.nc", "a") as ds:
        ds["parcon/not_in_target"][:] = 1.0
        for name, value in (
            ("fll_negative2", 2.0),
            ("fll_negative1", 1.0),
            ("fll_positive1", 1.0),
            ("fll_positive2", 2.0),
        ):
            ds["parcon"].createVariable(name, "f8", ("dim_phi", "dim_RZ"))[:] = value
        ds["magnetic_field"].createVariable("inv_g", "f8", ("dim_phi", "dim_RZ"))[:] = 1.0
        level = ds["multigrid/multigrid_plane001/mesh_lvl_001"]
        level.createDimension("stencil", 5)
        neighbors = np.zeros((9, 5, 5), dtype=np.int32)
        for row in range(9):
            x, z = row % 3, row // 3
            for oz in range(-2, 3):
                for ox in range(-2, 3):
                    if 0 <= x + ox < 3 and 0 <= z + oz < 3:
                        neighbors[row, oz + 2, ox + 2] = (z + oz) * 3 + x + ox + 1
        level.createVariable("index_neighbor", "i4", ("n_points", "stencil", "stencil"))[:] = (
            neighbors
        )
        plane = ds["multigrid/multigrid_plane001"]
        coarse = plane.createGroup("mesh_lvl_002")
        coarse.setncattr("spacing_f", 2.0)
        coarse.createDimension("n_points", 9)
        for name in ("cart_i", "cart_j", "pinfo"):
            coarse.createVariable(name, "i4", ("n_points",))[:] = level[name][:]
        for name, size in (
            ("restriction_lvl_001_to_002", 9),
            ("restriction_inner_lvl_001_to_002", 1),
            ("prolongation_lvl_002_to_001", 9),
        ):
            transfer = plane.createGroup(name)
            transfer.createDimension("rows", size + 1)
            transfer.createDimension("nnz", size)
            transfer.createVariable("i", "i4", ("rows",))[:] = np.arange(1, size + 2)
            transfer.createVariable("j", "i4", ("nnz",))[:] = np.arange(1, size + 1)
            transfer.createVariable("val", "f8", ("nnz",))[:] = 1.0
        maps = ds.createGroup("map_matrices")
        for name in ("negative2", "negative1", "positive1", "positive2"):
            group = maps.createGroup(f"map_{name}_plane001")
            group.createDimension("rows", 10)
            group.createDimension("nnz", 18)
            group.createVariable("i", "i4", ("rows",))[:] = 1 + 2 * np.arange(10)
            # Nontrivial row interpolation, shared by all phi planes.
            group.createVariable("j", "i4", ("nnz",))[:] = np.stack(
                (np.arange(9) + 1, (np.arange(9) + 1) % 9 + 1), axis=-1
            ).ravel()
            group.createVariable("val", "f8", ("nnz",))[:] = np.tile([0.9, 0.1], 9)
    return params
