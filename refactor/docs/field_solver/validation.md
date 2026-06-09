# Field Solver Validation

The first GMG validation case is an annulus weighted-Poisson manufactured
solution.

## Command

```bash
cd refactor
PYTHONPATH=src genejax-refactor-gmg-field-solver-audit --n 32 --levels 3 --batch-size 2
```

When scripts are not installed, the module can be run directly:

```bash
cd refactor
PYTHONPATH=src python -m genejax_refactor.cli.gmg_field_solver_audit --n 32 --levels 3 --batch-size 2
```

## Legacy Oracle

The audit CLI can optionally run the legacy prototype in a subprocess:

```bash
cd refactor
PYTHONPATH=src python -m genejax_refactor.cli.gmg_field_solver_audit \
  --n 32 \
  --levels 3 \
  --batch-size 2 \
  --legacy-oracle
```

This subprocess path is an oracle check, not a runtime dependency.  Refactor
source modules still do not import legacy `genejax`.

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

