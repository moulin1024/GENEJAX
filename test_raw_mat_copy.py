# test_amgx_matrix_upload_raw_jax.py

import os

# Must be set before JAX creates arrays.
os.environ["JAX_ENABLE_X64"] = "True"

import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as splinalg

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import pyamgx


def jax_ptr(x):
    """Return raw device pointer for a single-device JAX array."""
    return x.addressable_data(0).unsafe_buffer_pointer()


def make_spd_csr(n, scale=1.0):
    """
    Make a small diagonally dominant CSR matrix.

    AMGX mode dDDI expects:
      values  : float64
      indices : int32
      indptr  : int32
    """
    rng = np.random.default_rng(123)

    dense = scale * 0.1 * rng.random((n, n))
    dense += np.eye(n) * n

    M = sparse.csr_matrix(dense.astype(np.float64))
    M.indices = M.indices.astype(np.int32, copy=False)
    M.indptr = M.indptr.astype(np.int32, copy=False)

    return M


def make_jax_csr_from_scipy(M, gpu):
    """Copy SciPy CSR arrays to JAX GPU arrays."""
    with jax.default_device(gpu):
        row_jax = jnp.asarray(M.indptr, dtype=jnp.int32)
        col_jax = jnp.asarray(M.indices, dtype=jnp.int32)
        val_jax = jnp.asarray(M.data, dtype=jnp.float64)

    row_jax.block_until_ready()
    col_jax.block_until_ready()
    val_jax.block_until_ready()

    return row_jax, col_jax, val_jax


def make_jax_vector(x_host, gpu):
    with jax.default_device(gpu):
        x_jax = jnp.asarray(x_host, dtype=jnp.float64)

    x_jax.block_until_ready()
    return x_jax


def solve_with_amgx(A, b, x, solver, rhs_ptr, x0_ptr, n):
    """
    Upload RHS and initial guess from raw GPU pointers, solve,
    and return host solution.
    """
    b.upload_raw(rhs_ptr, n)
    x.upload_raw(x0_ptr, n)

    solver.setup(A)
    solver.solve(b, x)

    sol = np.empty(n, dtype=np.float64)
    x.download(sol)

    return sol


def main():
    print("JAX devices:", jax.devices())

    gpu_devices = jax.devices("gpu")
    assert gpu_devices, f"No JAX GPU device found: {jax.devices()}"

    gpu = gpu_devices[0]

    n = 5
    amgx_mode = "dDDI"

    # ------------------------------------------------------------------
    # Build first matrix and RHS.
    # ------------------------------------------------------------------

    M1 = make_spd_csr(n, scale=1.0)

    rhs_host = np.arange(1, n + 1, dtype=np.float64)
    x0_host = np.zeros(n, dtype=np.float64)

    row1_jax, col1_jax, val1_jax = make_jax_csr_from_scipy(M1, gpu)
    rhs_jax = make_jax_vector(rhs_host, gpu)
    x0_jax = make_jax_vector(x0_host, gpu)

    print("\nInitial JAX CSR arrays:")
    print("row:", row1_jax.dtype, row1_jax.shape, row1_jax.device)
    print("col:", col1_jax.dtype, col1_jax.shape, col1_jax.device)
    print("val:", val1_jax.dtype, val1_jax.shape, val1_jax.device)
    print("rhs:", rhs_jax.dtype, rhs_jax.shape, rhs_jax.device)
    print("x0: ", x0_jax.dtype, x0_jax.shape, x0_jax.device)

    assert row1_jax.dtype == jnp.int32
    assert col1_jax.dtype == jnp.int32
    assert val1_jax.dtype == jnp.float64
    assert rhs_jax.dtype == jnp.float64
    assert x0_jax.dtype == jnp.float64

    row1_ptr = jax_ptr(row1_jax)
    col1_ptr = jax_ptr(col1_jax)
    val1_ptr = jax_ptr(val1_jax)
    rhs_ptr = jax_ptr(rhs_jax)
    x0_ptr = jax_ptr(x0_jax)

    print("\nRaw JAX device pointers:")
    print("row1:", hex(row1_ptr))
    print("col1:", hex(col1_ptr))
    print("val1:", hex(val1_ptr))
    print("rhs: ", hex(rhs_ptr))
    print("x0:  ", hex(x0_ptr))

    # ------------------------------------------------------------------
    # Initialize AMGX.
    # ------------------------------------------------------------------

    pyamgx.initialize()

    cfg = rsc = A = b = x = solver = None

    try:
        cfg = pyamgx.Config().create_from_dict({
            "config_version": 2,
            "determinism_flag": 1,
            "exception_handling": 1,
            "solver": {
                "monitor_residual": 1,
                "solver": "BICGSTAB",
                "convergence": "RELATIVE_INI_CORE",
                "tolerance": 1e-12,
                "max_iters": 1000,
                "preconditioner": {
                    "solver": "NOSOLVER"
                }
            }
        })

        rsc = pyamgx.Resources().create_simple(cfg)

        A = pyamgx.Matrix().create(rsc, mode=amgx_mode)
        b = pyamgx.Vector().create(rsc, mode=amgx_mode)
        x = pyamgx.Vector().create(rsc, mode=amgx_mode)
        solver = pyamgx.Solver().create(rsc, cfg, mode=amgx_mode)

        # ------------------------------------------------------------------
        # Test 1: upload matrix directly from JAX GPU pointers.
        # ------------------------------------------------------------------

        print("\nUploading matrix with A.upload_raw(...) from JAX GPU pointers")

        A.upload_raw(
            row_ptrs_addr=row1_ptr,
            col_indices_addr=col1_ptr,
            data_addr=val1_ptr,
            nrows=n,
            nnz=M1.nnz,
            block_dims=[1, 1],
            shape=M1.shape,
        )

        sol1 = solve_with_amgx(
            A=A,
            b=b,
            x=x,
            solver=solver,
            rhs_ptr=rhs_ptr,
            x0_ptr=x0_ptr,
            n=n,
        )

        scipy_sol1 = splinalg.spsolve(M1, rhs_host)

        print("\nAMGX solution after upload_raw:")
        print(sol1)

        print("\nSciPy solution for M1:")
        print(scipy_sol1)

        err1 = np.max(np.abs(sol1 - scipy_sol1))
        print("\nmax abs error M1:")
        print(err1)

        assert np.allclose(sol1, scipy_sol1, rtol=1e-8, atol=1e-8)

        print("\nOK: Matrix.upload_raw from JAX GPU pointers works.")

        # ------------------------------------------------------------------
        # Test 2: replace coefficients in-place from another JAX GPU pointer.
        #
        # Important: replacement keeps the same sparsity pattern.
        # Therefore M2 must have the same CSR structure as M1.
        # ------------------------------------------------------------------

        print("\nTesting A.replace_coefficients_raw(...)")

        # Same structure, different coefficients.
        # Since M1 here is dense CSR, the structure remains the same.
        M2 = M1.copy()
        M2.data = (2.0 * M1.data + 0.25).astype(np.float64)

        # Preserve int32 structure.
        M2.indices = M2.indices.astype(np.int32, copy=False)
        M2.indptr = M2.indptr.astype(np.int32, copy=False)

        # Sanity check: same sparsity pattern.
        assert M2.nnz == M1.nnz
        assert np.array_equal(M2.indptr, M1.indptr)
        assert np.array_equal(M2.indices, M1.indices)

        with jax.default_device(gpu):
            val2_jax = jnp.asarray(M2.data, dtype=jnp.float64)

        val2_jax.block_until_ready()

        print("val2:", val2_jax.dtype, val2_jax.shape, val2_jax.device)

        assert val2_jax.dtype == jnp.float64

        val2_ptr = jax_ptr(val2_jax)
        print("val2:", hex(val2_ptr))

        A.replace_coefficients_raw(val2_ptr)

        # Use zero initial guess again.
        sol2 = solve_with_amgx(
            A=A,
            b=b,
            x=x,
            solver=solver,
            rhs_ptr=rhs_ptr,
            x0_ptr=x0_ptr,
            n=n,
        )

        scipy_sol2 = splinalg.spsolve(M2, rhs_host)

        print("\nAMGX solution after replace_coefficients_raw:")
        print(sol2)

        print("\nSciPy solution for M2:")
        print(scipy_sol2)

        err2 = np.max(np.abs(sol2 - scipy_sol2))
        print("\nmax abs error M2:")
        print(err2)

        assert np.allclose(sol2, scipy_sol2, rtol=1e-8, atol=1e-8)

        print("\nOK: Matrix.replace_coefficients_raw from JAX GPU pointer works.")

        print("\nALL TESTS PASSED.")

    finally:
        if solver is not None:
            solver.destroy()
        if x is not None:
            x.destroy()
        if b is not None:
            b.destroy()
        if A is not None:
            A.destroy()
        if rsc is not None:
            rsc.destroy()
        if cfg is not None:
            cfg.destroy()

        pyamgx.finalize()


if __name__ == "__main__":
    main()
