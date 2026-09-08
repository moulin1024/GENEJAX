# Field Equations

This page defines the boundary for backend-neutral field equation requests.

## Planned Scope

- quasineutrality request: implemented in `field_solver/equations`
- Ampere request: implemented in `field_solver/equations`
- Ohm law request: implemented in `field_solver/equations`
- parallel magnetic perturbation request: planned

## Design Goal

Physics should declare equation requests. Solver backends decide whether those
requests lower to direct solves, multigrid, matrix-free operators, or another
implementation.

## Current Adapter Slice

The concrete adapter now lives under `field_solver/equations`:

```text
physics coefficients
  -> co/xi/lambda hierarchy
  -> FieldEquationRequest
  -> solver policy
```

This keeps equation-specific formulas out of GMG internals and out of runtime
stage orchestration.

## Open Questions

- Which coefficients are operator-owned versus solver-owned?
- Which diagnostics are required across solver backends?
