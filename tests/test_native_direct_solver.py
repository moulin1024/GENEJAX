"""Independent numerical checks for the portable CSR direct fallback."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse
from scipy.sparse.linalg import spsolve

from genejax.field_solver.hierarchy import FieldSolverStatic
from genejax.field_solver.stage import direct
from genejax.field_solver.stage.direct_banded import build_banded_solver


def test_native_direct_matches_scipy_with_pivoting_fill_and_reordering():
    rng = np.random.default_rng(712)
    # Include a required row pivot, asymmetric bands, and a shuffled 2D stencil.
    pivot = sparse.csr_matrix([[0., 2., 0., 0.], [3., 4., 5., 0.],
                               [0., 6., 7., 8.], [0., 0., 9., 10.]])
    band = sparse.diags([rng.uniform(.2, 1., 18), np.full(21, 4.),
                         rng.uniform(.2, 1., 20)], [-3, 0, 1], shape=(21, 21)).tocsr()
    t = sparse.diags([-np.ones(8), np.full(9, 4.), -np.ones(8)], [-1, 0, 1])
    grid = (sparse.kronsum(t, t)).tocsr()
    order = rng.permutation(grid.shape[0])
    grid = grid[order][:, order].tocsr()
    for matrix in (sparse.eye(1, format="csr"), pivot, band, grid):
        solve = build_banded_solver(matrix.indices, matrix.indptr)
        # Reuse the pattern with changed numerical values and a zero RHS.
        values = jnp.asarray(np.stack([matrix.data, 1.25 * matrix.data, matrix.data]))
        rhs = rng.normal(size=(3, matrix.shape[0]))
        rhs[-1] = 0
        actual = jax.jit(jax.vmap(solve))(values, jnp.asarray(rhs))
        assert actual.devices() == jax.device_put(jnp.asarray(rhs)).devices()
        for data, b, x in zip(np.asarray(values), rhs, np.asarray(actual), strict=True):
            # SciPy sorts CSR indices in place; each oracle must own its arrays.
            a = sparse.csr_matrix((data, matrix.indices, matrix.indptr), shape=matrix.shape, copy=True)
            np.testing.assert_allclose(x, spsolve(a, b), rtol=1e-11, atol=1e-12)
            np.testing.assert_allclose(a @ x, b, rtol=1e-11, atol=1e-12)


def test_native_direct_sums_duplicate_entries_and_rejects_singular_results(monkeypatch):
    # Duplicate (0, 0) entries cancel, requiring a row pivot after assembly.
    indices = np.array([0, 0, 1, 0, 1], dtype=np.int32)
    indptr = np.array([0, 3, 5], dtype=np.int32)
    data = jnp.array([1., -1., 2., 3., 4.], dtype=jnp.float64)
    static = FieldSolverStatic({"n_points": 2, "indices": indices, "indptr": indptr,
                                "row_ids": np.array([0, 0, 0, 1, 1])})
    monkeypatch.setattr(direct, "_uses_rocm", lambda: True)
    actual, diagnostics = direct._solve_csr_data_batch(data[None, :], jnp.array([[4., 11.]]), static)
    np.testing.assert_allclose(actual, [[1., 2.]], rtol=1e-12, atol=1e-12)
    assert np.max(diagnostics.max_relative_residual) < 1e-12
    with pytest.raises(np.linalg.LinAlgError, match="singular matrix"):
        direct._solve_csr_data_batch(jnp.zeros((1, 5)), jnp.ones((1, 2)), static)


def test_native_direct_single_request_matches_csr_batch(monkeypatch, tmp_path):
    from genejax.field_solver.equations import assemble_ampere_request
    from genejax.workflows import RunRequest, build_static_model_from_request
    from test_run_workflow import _write_case

    params = _write_case(tmp_path, n_timesteps=0)
    model = build_static_model_from_request(RunRequest.from_paths(params, field_solver="direct"))
    static = model.field_static
    source = jnp.arange(static.field_solver_arrays["n_points"], dtype=jnp.float64)
    request = assemble_ampere_request(source, static, model.field_caches)
    monkeypatch.setattr(direct, "_uses_rocm", lambda: True)
    actual, info = direct.solve_field_request_direct(request, static)
    batch, diagnostics = direct.solve_field_requests_direct([request], static)
    data = np.asarray(direct._request_csr_data(request, static))
    arrays = static.field_solver_arrays
    matrix = sparse.csr_matrix((data, np.asarray(arrays["indices"]), np.asarray(arrays["indptr"])))
    np.testing.assert_allclose(actual, spsolve(matrix, np.asarray(request.rhs)), rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(batch[0], actual, rtol=1e-12, atol=1e-12)
    assert info["max_relative_residual"] < 1e-12
    assert diagnostics.max_relative_residual[0] < 1e-12
