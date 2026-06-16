from __future__ import annotations

import numpy as np

from genejax_refactor.field_solver.hierarchy import make_host_level


def test_dirichlet_boundary_rows_do_not_require_upstream_points() -> None:
    cart_i = np.asarray([0, 1], dtype=np.int32)
    cart_j = np.asarray([0, 0], dtype=np.int32)
    pinfo = np.asarray([2, 2], dtype=np.int32)
    index_neighbor = np.zeros((2, 3, 3), dtype=np.int32)
    index_neighbor[0, 1, 2] = 2

    level = make_host_level(
        cart_i,
        cart_j,
        pinfo,
        spacing=1.0,
        level_index=0,
        index_neighbor=index_neighbor,
    )

    np.testing.assert_array_equal(level["boundary_nnz"], np.asarray([1, 1], dtype=np.int32))
    np.testing.assert_array_equal(level["boundary_cols"][:, 0], np.asarray([1, 2], dtype=np.int32))
    np.testing.assert_array_equal(level["boundary_values_dirichlet"][:, 0], np.ones((2,), dtype=np.float64))
