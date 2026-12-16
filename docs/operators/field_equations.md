# Field Equations

This page defines the boundary for backend-neutral field equation requests.

## Implemented Scope

- quasineutrality request: implemented in `field_solver/equations`
- Ampere request: implemented in `field_solver/equations`
- Ohm law request: implemented in `field_solver/equations`
- parallel magnetic perturbation (`bpar`): implemented (`source` and `field` modes)

## Design Goal

Physics declares equation requests. Solver backends lower those requests to
HYPRE (BoomerAMG+PCG via XLA FFI) or the sparse direct verification oracle.

## Current Adapter Slice

The concrete adapter lives under `field_solver/equations`:

```text
physics coefficients
  -> single-layer co/xi/lambda inputs
  -> FieldEquationRequest
  -> solver policy (HYPRE | direct)
```

This keeps equation-specific formulas out of HYPRE/direct solver internals and
out of runtime stage orchestration.

## Open Questions

- Which coefficients are operator-owned versus solver-owned?
- Which diagnostics are required across solver backends?
