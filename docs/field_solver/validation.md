# Field Solver Validation

The standalone HYPRE validation case is an annulus weighted-Poisson
manufactured solution on a compressed cut-cell mesh.

## Command

```bash
PYTHONPATH=src genejax-hypre-field-solver-audit --n 64 --batch-size 4
```

When scripts are not installed, the module can be run directly:

```bash
PYTHONPATH=src python -m genejax.cli.hypre_field_solver_audit --n 64 --batch-size 4
```

## Acceptance

The audit reports:

- relative solution error
- relative residual norm
- iteration count
- finest-level active and inner point counts

The default acceptance criteria require:

- solution relative error <= `1e-6`
- residual relative norm <= `5 * rtol`
- iterations <= `maxiter`
