# Field Solver Overview

The field-solver package owns linear solves for field equations.  It is not a
physics-operator package and it is not a runtime package.

## First Implemented Slice

The first implemented slice is a compressed-grid geometric multigrid solver for
a five-point weighted-Poisson operator:

```text
host hierarchy
  -> JAX hierarchy
  -> field inputs
  -> field solve stage
  -> field-equation adapter
  -> rediscretized 5-point operator levels
  -> batched BiCGSTAB + GMG V-cycle preconditioner
  -> field solve outputs
```

This slice is validated by an annulus manufactured-solution problem.  The
field-equation adapter now connects quasineutrality, Ampere, and Ohm coefficient
rules to the same solver request contract.

## Ownership Boundaries

- `field_solver.hierarchy`: static mesh hierarchy and transfer metadata
- `field_solver.inputs`: source buffers for field-equation adapters
- `field_solver.ohm`: dynamic Ohm input builder
- `field_solver.equations`: physics equation coefficients to solver requests
- `field_solver.operators`: matrix-free operator coefficients and matvecs
- `field_solver.gmg.transfer`: restriction, prolongation, boundary projection
- `field_solver.gmg.smoother`: level smoothers
- `field_solver.gmg.krylov`: Krylov iteration
- `field_solver.gmg.solver`: high-level GMG-preconditioned solve
- `field_solver.stage`: per-plane field solve orchestration
- `field_solver.validation`: solver-specific validation cases

Field-solver modules follow the package dependency rules.

## Non-Goals For This Slice

- coupling to the production runtime lifecycle
- constructing static/collision/dynamic kinetic RHS terms
- composing RK stage updates
- sharded multi-device execution
- PARALLAX `mesh.nc` hierarchy loading

Those are separate adapter layers.  The solver core must stay small enough that
each extension is visible as a new module, not another branch inside one large
solver file.
