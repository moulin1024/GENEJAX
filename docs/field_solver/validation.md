# Field Solver Validation

The first GMG validation case is an annulus weighted-Poisson manufactured
solution.

## Command

```bash
PYTHONPATH=src genejax-gmg-field-solver-audit --n 32 --levels 3 --batch-size 2
```

When scripts are not installed, the module can be run directly:

```bash
PYTHONPATH=src python -m genejax.cli.gmg_field_solver_audit --n 32 --levels 3 --batch-size 2
```

## Acceptance

The audit reports:

- relative solution error
- relative residual norm
- iteration count
- active and inner point counts per level

The small default CI case requires:

- solution relative error <= `1e-6`
- residual relative norm <= `5 * rtol`
- iterations <= `maxiter`
