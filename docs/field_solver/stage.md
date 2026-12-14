# Field Solve Stage

The field solve stage is the narrow orchestration layer inside the field-solver
subsystem.

It connects:

```text
MaxwellFieldInputs / OhmInputs
  -> FieldEquationRequest
  -> solver policy
  -> FieldSolveOutputs
```

It is not the RK stage lifecycle and does not own kinetic RHS construction.

## Current Outputs

`FieldSolveOutputs` contains:

- `phi`
- `apar`
- `bpar`
- `epar`
- `diagnostics`

The first implementation solves:

- quasineutrality for `phi`
- Ampere for `apar`
- optional Ohm law for `epar`

Ohm inputs can now be produced by `field_solver.ohm`, but the stage layer still
accepts them as explicit `OhmInputs` so that upstream runtime/RK code decides
when and how pre-dynamic RHS terms are computed.

`bpar` is currently policy-controlled:

- `source`: pass through `MaxwellFieldInputs.b_bpar`
- `zero`: emit zeros with the same shape

This keeps the first stage slice explicit about the missing parallel magnetic
field solve.

## Placement

`FieldSolverPlacement` records whether a stage runs the field solve locally or
delegates it to a dedicated field-solver role. The current implementation only
records this placement in `FieldSolveDiagnostics`; it does not move data,
launch a separate backend service, or execute communication.

The default placement is local single-device execution.

## Solver Policy

`FieldSolvePolicy` controls:

- tolerance (`tol`)
- absolute tolerance (`atol`)
- max iterations (`maxiter`)
- `bpar_mode` (`"source"` or `"zero"`)

Backend-specific HYPRE BoomerAMG, Krylov, and IPC worker knobs live separately
in `genejax.model.policies.HyprePolicy`. The stage policy is intentionally small:
it selects convergence targets without constructing coefficients, source buffers,
or sharding layouts.

## Boundaries

The stage package owns:

- per-plane request assembly
- calling the configured solver
- stacking field outputs
- collecting stable diagnostics
- recording field-solver placement

The stage package does not own:

- RK step composition
- distribution updates
- static/collision/dynamic kinetic RHS
- sharding collectives
- backend offload or data transfer
- observer/runtime events
