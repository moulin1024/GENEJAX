# Field Solver Overview

The field-solver package owns linear solves for field equations. It is not a
physics-operator package and it is not a runtime package.

## Production Solver Pipeline

Production solves use distributed **HYPRE** (ParCSR PCG + BoomerAMG) bound via
XLA FFI in `backend/jax/hypre/`, with a small SciPy/JAX banded `direct` solver
retained solely as an exact verification oracle for small-mesh tests:

```text
finest mesh level (mesh_lvl_001)
  -> field inputs (MaxwellFieldInputs / OhmInputs)
  -> field solve stage (FieldSolvePolicy)
  -> lazily bound HYPRE backend (backend/jax/hypre/)
  -> GPU direct / CUDA IPC worker pool / CPU host fallback
  -> FieldSolveOutputs + exact unscaled per-plane L2 diagnostics
```

This pipeline is validated against both the direct oracle and an annulus
weighted-Poisson manufactured-solution problem (`genejax-hypre-field-solver-audit`).

## Ownership Boundaries

- `field_solver.hierarchy`: finest-level static mesh and CSR template metadata
- `field_solver.inputs`: source buffers for Maxwell equations
- `field_solver.ohm`: dynamic Ohm input builder
- `field_solver.equations`: physics equation coefficients and static caches
- `field_solver.operators`: five-point stencil coefficients and residual matvecs
- `field_solver.stage`: per-plane stage orchestration, `FieldSolvePolicy`,
  backend-neutral `FieldSolverBackend` registry, and small-mesh `direct` oracle
- `field_solver.validation`: standalone annulus MMS validation case
- `backend.jax.hypre`: concrete HYPRE XLA FFI lowering (CUDA + CPU + MPI RZ)

`field_solver` modules follow strict architecture layer boundaries and never
import `genejax.backend`, `genejax.runtime`, `genejax.timestep`, or `genejax.cli`.
