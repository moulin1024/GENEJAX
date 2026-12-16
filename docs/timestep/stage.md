# Kinetic-Field Stage

`timestep.stage` owns the smallest coupled stage orchestration boundary.

It is the first layer allowed to compose kinetic RHS builders with field-solver
stage functions:

```text
kinetic pre-dynamic RHS
  -> Ohm input adapter
  -> field solve
  -> kinetic dynamic RHS
  -> full kinetic RHS
```

## Responsibilities

- call typed kinetic pre-dynamic builders
- build Ohm inputs from the typed pre-dynamic RHS
- call the field-solver stage to obtain `phi`, `apar`, `bpar`, and optional
  `epar`
- inject solved `epar` into induction inputs
- call typed kinetic dynamic builders
- compose and retain nested diagnostics

## Non-Responsibilities

- implementing kinetic terms
- implementing Ohm reductions
- implementing HYPRE solves or field-equation assembly
- RK stage scheduling
- backend lowering
- runtime events
- sharding collectives

## Contract

`KineticFieldStageInputs` contains:

- `distribution`
- `static_inputs`
- `collision_inputs`
- `induction_inputs`
- `field_inputs`
- `field_static`
- `field_caches`
- `ohm_arrays`
- optional field policy and initial guess
- optional `sharding_layout`
- `communication_plan`

`timestep.stage_inputs.build_kinetic_field_stage_inputs` is the current
contract builder from `StageContext` to `KineticFieldStageInputs`. It consumes
`StaticModel` and `DynamicState` records but does not run field solves.
It also propagates the resolved stage sharding layout without executing
collectives.

`stage_communication_plan(inputs)` returns the communication plan declared for
the stage. `build_kinetic_field_stage_inputs(...)` now builds this plan by
combining kinetic term plans, field-solver placement requirements, runtime shard
context requirements, and explicit per-stage overlays.

`evaluate_kinetic_field_stage` performs:

```text
static_inputs + collision_inputs
  -> build_pre_dynamic_kinetic_rhs
  -> build_ohm_inputs_from_kinetic_pre_dynamic
  -> solve_field_stage(..., ohm_inputs=...)
  -> induction inputs with fields["epar"]
  -> build_dynamic_kinetic_rhs
  -> combine_full_kinetic_terms
```

`KineticFieldStageOutputs` contains:

- `pre_dynamic`
- `ohm_inputs`
- `fields`
- `dynamic`
- `full`
- `diagnostics`

`KineticFieldStageDiagnostics` retains:

- pre-dynamic kinetic diagnostics
- field-solve diagnostics
- dynamic kinetic diagnostics
- full RHS diagnostics
- stage communication plan

## Dependency Direction

The allowed dependency shape is:

```text
kinetic         field_solver
      \         /
       timestep.stage
```

`kinetic` must not import `field_solver` or `timestep`. `field_solver` must not
import `timestep`. `timestep.stage` may import both because it owns the
orchestration boundary.

## Current Implementation

The current evaluator is executable but still narrow:

- Ohm input construction and field solve are delegated through injectable
  callables.
- The default callables use the real Ohm adapter and real field stage.
- Unit tests use fake callables to validate ordering and diagnostics without
  constructing full field-solver caches.
- A smoke integration test uses the real Ohm adapter and real HYPRE field stage
  on a single-layer annulus mesh to verify that `pre_dynamic -> OhmInputs ->
  epar -> dynamic -> total` is executable end to end.
- Sharded RK tests can call this evaluator from prepared stage inputs while
  injecting fake Ohm/field-solver hooks, exercising the stage orchestration
  boundary without requiring full field-solver fixtures in every test.
- Production bounded-memory runs compose the same logical coupling inside
  `JaxLoweredStageBundle` (`OwnedTileKernels` / `RZTileKernels` +
  `JaxFieldBridge`).
