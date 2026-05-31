from __future__ import annotations

from pathlib import Path

import netCDF4
import numpy as np

from genejax.workflows.build_mesh.schema import create_multigrid_level, create_structured_rz_grid
from genejax.workflows.build_mesh.topology import cart_index_neighbor, redblack_indices_for_topology


def test_create_structured_rz_grid_writes_dense_cartesian_view(tmp_path: Path) -> None:
    mesh_path = tmp_path / "mesh.nc"
    topo = {
        "cart_i": np.asarray([2, 3, 2, 4], dtype=np.int32),
        "cart_j": np.asarray([5, 5, 6, 6], dtype=np.int32),
        "pinfo": np.asarray([1, 2, 3, 1], dtype=np.int32),
        "district": np.asarray([10, 20, 30, 40], dtype=np.int32),
        "not_ghost": np.asarray([1.0, 1.0, 0.0, 1.0], dtype=np.float64),
        "not_filler": np.ones((4,), dtype=np.float64),
        "buf_zone": np.asarray([0, 1, 0, 2], dtype=np.int32),
        "r": np.asarray([1.2, 1.3, 1.2, 1.4], dtype=np.float64),
        "z": np.asarray([-0.1, -0.1, 0.0, 0.0], dtype=np.float64),
        "spacing": np.asarray(0.1, dtype=np.float64),
        "xmin": np.asarray(1.1, dtype=np.float64),
        "ymin": np.asarray(-0.5, dtype=np.float64),
    }

    with netCDF4.Dataset(mesh_path, "w") as mesh:
        create_structured_rz_grid(mesh, topo)

    with netCDF4.Dataset(mesh_path) as mesh:
        group = mesh["RZ_grid_structured"]
        np.testing.assert_array_equal(np.asarray(group["cart_i"][:]), np.asarray([2, 3, 4], dtype=np.int32))
        np.testing.assert_array_equal(np.asarray(group["cart_j"][:]), np.asarray([5, 6], dtype=np.int32))
        np.testing.assert_array_equal(
            np.asarray(group["point_index0"][:]),
            np.asarray([[0, 2], [1, -1], [-1, 3]], dtype=np.int32),
        )
        np.testing.assert_array_equal(
            np.asarray(group["point_index"][:]),
            np.asarray([[1, 3], [2, 0], [0, 4]], dtype=np.int32),
        )
        np.testing.assert_array_equal(
            np.asarray(group["active_mask"][:]),
            np.asarray([[1, 1], [1, 0], [0, 1]], dtype=np.int8),
        )
        np.testing.assert_array_equal(
            np.asarray(group["inner_mask"][:]),
            np.asarray([[1, 0], [0, 0], [0, 1]], dtype=np.int8),
        )
        np.testing.assert_array_equal(
            np.asarray(group["boundary_mask"][:]),
            np.asarray([[0, 0], [1, 0], [0, 0]], dtype=np.int8),
        )
        np.testing.assert_array_equal(
            np.asarray(group["ghost_mask"][:]),
            np.asarray([[0, 1], [0, 0], [0, 0]], dtype=np.int8),
        )
        assert float(np.asarray(group["spacing"][...])) == 0.1
        assert int(np.asarray(group["i_min"][...])) == 2
        assert int(np.asarray(group["j_min"][...])) == 5


def test_create_multigrid_level_writes_legacy_and_structured_paths(tmp_path: Path) -> None:
    mesh_path = tmp_path / "mesh.nc"
    cart_i = np.asarray([1, 2, 1, 2], dtype=np.int32)
    cart_j = np.asarray([1, 1, 2, 2], dtype=np.int32)
    pinfo = np.ones((4,), dtype=np.int32)
    topo = {
        "cart_i": cart_i,
        "cart_j": cart_j,
        "pinfo": pinfo,
        "district": np.asarray([1, 1, 1, 1], dtype=np.int32),
        "inner_indices": np.asarray([1, 2, 3, 4], dtype=np.int32),
        "boundary_indices": np.asarray([], dtype=np.int32),
        "ghost_indices": np.asarray([], dtype=np.int32),
        "index_neighbor": cart_index_neighbor(cart_i, cart_j, size_neighbor=2),
        "redblack_indices": redblack_indices_for_topology(cart_i, cart_j, pinfo),
        "spacing": np.asarray(0.5, dtype=np.float64),
    }

    with netCDF4.Dataset(mesh_path, "w") as mesh:
        create_multigrid_level(mesh, topo, n_levels=2)

    with netCDF4.Dataset(mesh_path) as mesh:
        assert "multigrid" in mesh.groups
        assert "multigrid_structured" in mesh.groups
        legacy_plane = mesh["multigrid"]["multigrid_plane001"]
        structured_plane = mesh["multigrid_structured"]["multigrid_plane001"]
        assert "restriction_lvl_001_to_002" in legacy_plane.groups
        assert "prolongation_lvl_002_to_001" in legacy_plane.groups
        assert "mesh_lvl_001" in structured_plane.groups
        assert "mesh_lvl_002" in structured_plane.groups
        assert "transfer_lvl_001_to_002" in structured_plane.groups

        level1 = structured_plane["mesh_lvl_001"]
        np.testing.assert_array_equal(
            np.asarray(level1["point_index0"][:]),
            np.asarray([[0, 2], [1, 3]], dtype=np.int32),
        )
        np.testing.assert_array_equal(
            np.asarray(level1["inner_mask"][:]),
            np.ones((2, 2), dtype=np.int8),
        )

        level2 = structured_plane["mesh_lvl_002"]
        np.testing.assert_array_equal(np.asarray(level2["point_index0"][:]), np.asarray([[0]], dtype=np.int32))
        assert float(np.asarray(level2["spacing"][...])) == 1.0

        transfer = structured_plane["transfer_lvl_001_to_002"]
        np.testing.assert_array_equal(
            np.asarray(transfer["parent_index0"][:]),
            np.zeros((2, 2), dtype=np.int32),
        )
        np.testing.assert_allclose(
            np.asarray(transfer["restriction_weight"][:]),
            np.full((2, 2), 0.25, dtype=np.float64),
            rtol=0.0,
            atol=0.0,
        )
        np.testing.assert_array_equal(
            np.asarray(transfer["coarse_child_count"][:]),
            np.asarray([[4]], dtype=np.int32),
        )
        assert int(np.asarray(transfer["ratio_i"][...])) == 2
        assert int(np.asarray(transfer["ratio_j"][...])) == 2
