# GMG Field Solver

The GMG field solver accepts an explicit hierarchy of rediscretized operators.
It does not know which physics equation produced the coefficients.

## Solver Contract

Inputs:

- `coeffs`: finest-level batched 5-point coefficients
- `rhs`: full compressed right-hand side, including boundary rows
- `diag`: finest-level Jacobi diagonal
- `static.field_solver_arrays`: hierarchy metadata
- `level_operators`: rediscretized operator and diagonal for each GMG level

Output:

- full compressed solution
- stable diagnostics:
  - `iterations`
  - `max_residual_norm`
  - `max_relative_residual`

## Algorithm

The current implementation uses:

- rediscretized five-point operators on all levels
- full-weighting restriction for inner residuals
- piecewise-constant prolongation
- weighted-Jacobi smoothing
- BiCGSTAB around one GMG V-cycle preconditioner
- optional fp32/fp64 preconditioner precision, controlled by runtime policy

The solver is batched from the start.  Batching is part of the contract because
future sharded execution will distribute independent planes or cases across
devices.

This is a refactor-native JAX solver policy.  It is audited with MMS and tight
GMG-vs-manufactured-reference checks; it intentionally does not use the GENEX
GMG checkpoint output as a numerical oracle because that path uses a different
GMRES/GSRB policy.

## File-Size Rule

The legacy implementation allowed one file to own assembly, hierarchy transfer,
smoothing, Krylov iteration, structured layout conversion, and diagnostics.  The
refactor treats each as a separate module.  New features should extend the
nearest narrow module or create a new adapter; they should not widen
`gmg/solver.py`.
