# Native direct fallback for ROCm

The direct field solver automatically uses native JAX banded elimination when
the active device reports a ROCm platform version. CPU and CUDA retain JAX's
existing CSR `spsolve`. Both the single-request and batched field-solve entry
points use the same dispatch. The public `field_solver="direct"` option is unchanged.

## Why this implementation

[JAX's sparse direct solver](https://docs.jax.dev/en/latest/_autosummary/jax.experimental.sparse.linalg.spsolve.html)
documents CUDA support and a SciPy CPU fallback, but no ROCm implementation.
[KLUJAX](https://github.com/flaport/klujax) wraps SuiteSparse on CPU only.
[hipSOLVER's sparse compatibility API](https://rocm.docs.amd.com/projects/hipSOLVER/en/develop/howto/usage.html)
has limitations, including sparse QR paths that densify and Cholesky paths
that use host SuiteSparse. These do not provide a suitable drop-in JAX ROCm
sparse direct solve for our general field equations.

## Algorithm and ownership

The fixed CSR sparsity pattern is analyzed once per `FieldSolverStatic` object.
SciPy reverse Cuthill–McKee proposes a symmetric permutation; the original
ordering is retained if it gives equal or smaller band storage. No matrix
values or right-hand sides are solved on the host.

The compiled numerical solve sums CSR entries into band storage, scales rows,
performs Gaussian elimination with partial row pivoting, and back-substitutes.
The band includes the additional upper fill introduced by pivoting, following
the [standard banded LU storage bound](https://www.netlib.org/lapack/explore-html/db/df8/group__gbsv_gaff55317eb3aed2278a85919a488fec07.html). All these
operations use JAX on the selected device, without host callbacks or ROCm FFI.
The structural plan is cached on the owning static object, not in a global
cache. Matrix values and right-hand sides remain dynamic so the plan can be
reused at every field stage.

Single and batch APIs retain their existing host result/diagnostic interfaces.
Residuals are evaluated against the original CSR matrix. A singular matrix or
nonfinite solution raises `numpy.linalg.LinAlgError` instead of returning invalid
fields. Very ill-conditioned matrices can still have inaccurate solutions;
finite output alone is not an accuracy guarantee. This is an internal field
solver fallback; differentiating through pivot choices is not a supported API.

## Cost and limits

This is banded direct algebra for sparse mesh operators, not a general-purpose
multifrontal sparse factorization. With lower bandwidth `l` and upper bandwidth
`u` after ordering, band storage is O(n (2l + u + 1)) and elimination work is
O(n l (l + u)). Wide-band graphs can approach dense cost. A plan needing more
than 512 MiB for float64 band storage is rejected before device allocation;
workspace/compiler temporaries consume additional memory. Use HYPRE
(`--field-solver hypre`) for large mesh solves. This fallback has no production
throughput claim.

## Validation

`tests/test_native_direct_solver.py` compares to independent SciPy sparse solves,
including required pivots, asymmetric bands, a permuted 2D stencil, duplicate
entries, changed coefficients, zero RHS, and singular systems. It exercises
JIT, batching, device placement, and both field-solver entry points. The existing
phi workflow parity test also runs with native dispatch forced, comparing every
field and distribution at each timestep against the default direct solve.
The ROCm CI job exercises automatic dispatch on actual AMD hardware.
