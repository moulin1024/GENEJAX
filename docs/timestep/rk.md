# RK Stage Orchestration

`timestep.rk` adapts the coupled stage evaluator to the fixed-step
Runge-Kutta interface in `numerics.time_integration`.

It is intentionally thinner than `timestep.stage`:

```text
stage_input_builder(t, state, args, stage_index)
  -> stage_evaluator(stage_inputs)
  -> derivative = stage_outputs.full.total
  -> ExplicitRungeKutta.step
```

## Responsibilities

- call a user-provided stage input builder for each RK stage
- call a user-provided stage evaluator
- extract `stage_outputs.full.total` as the time derivative
- return the `StepResult` produced by the numeric RK stepper
- preserve one diagnostics object per RK stage

## Non-Responsibilities

- building kinetic inputs
- solving fields
- knowing state layout
- choosing sharding
- backend lowering
- runtime events

## Contract

`build_stage_term` converts two injected callables into the Diffrax-like term
shape used by `ExplicitRungeKutta`:

```text
term(t, state, args, stage_index=i) -> (derivative, diagnostics)
```

`step_kinetic_field_rk` performs one RK step:

```text
state
  -> ExplicitRungeKutta.step(term, state, state_update=...)
  -> StepResult(state, derivative, stage_diagnostics)
```

`state_update` is external. RK orchestration does not inspect the state object
or assume that the evolved value is only the distribution.

## Current Validation

The contract tests cover two levels:

- a fake stage evaluator verifies RK call order, stage indices, derivative
  extraction, and diagnostics retention
- a smoke integration test runs the default classical RK4 stepper with the real
  kinetic-field stage evaluator, real Ohm adapter, and real HYPRE field solve
  on a single-layer annulus mesh

The RK4 smoke test uses a constant-RHS fixture so the final state can be checked
against `state + dt * derivative` while still exercising all four RK stages. It
builds each stage input through:

```text
DynamicState + StaticModel
  -> StageContext
  -> build_kinetic_field_stage_inputs(..., overlays=...)
```

rather than hand-writing `KineticFieldStageInputs` in the RK test. The overlay
path injects state-dependent collision arrays for each RK stage.

## Dependency Direction

Allowed direct dependencies:

- `numerics.time_integration`
- `timestep` records/helpers

Forbidden direct dependencies:

- `kinetic`
- `field_solver`
- `runtime`
- `backend`
- `cli`

This keeps multi-stage time integration separate from the kinetic-field stage
implementation. Production integrators (`timestep.integrators`,
`timestep.bounded_runner`, `timestep.lsrk54_runner`) follow the same boundary
by programming against the `LoweredStageBundle` protocol.
