# GMG Linear Solves

`gmg_linear_solves/` contains the matrix-free geometric multigrid solver used
by the JAX runtime field equations.

The package owns:

- rediscretized hierarchy operator construction,
- matrix-free 5-point field operator matvecs,
- restriction, prolongation, and boundary projection,
- weighted-Jacobi smoothing,
- one V-cycle GMG preconditioner,
- JAX BiCGSTAB with GMG preconditioning.

The public API is intentionally small:

- `build_field_operator_hierarchy_jax`
- `solve_field_operator_multigrid`
- `field_operator_residual_jax` for audit diagnostics

Restriction/prolongation, smoothers, V-cycle application, and matrix-free
matvecs are implementation details inside this package.

The JAX execution path still assembles the finest field-equation coefficients and the
deterministic `spsolve` audit system.  Production `multigrid` solves call into
this package.
