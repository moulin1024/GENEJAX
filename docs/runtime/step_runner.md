# Runtime Step Runner

The runtime step runner is the first runtime skeleton. It owns lifecycle events
around an injected timestep function, not timestep implementation details.

```text
RuntimePlan + DynamicState
  -> run_one_step(step_function=...)
  -> RuntimeStepResult
```

The multi-step loop wraps the same single-step runner:

```text
RuntimePlan + DynamicState
  -> run_steps(num_steps, step_function=...)
  -> RuntimeRunResult
```

## Responsibilities

- hold a `RuntimePlan`
- call an injected step function
- emit `step_started`
- emit `step_finished`
- return the next `DynamicState`
- preserve diagnostics from the injected step function
- aggregate per-step results in the multi-step loop
- aggregate lifecycle events in execution order
- optionally dispatch events to runtime observers

## Non-Responsibilities

- parsing case files
- loading mesh artifacts
- constructing static model arrays
- building kinetic or field-solver inputs
- choosing backend lowering
- implementing observer behavior
- collecting timing or memory samples

## Records

`RuntimePlan` contains:

- `static_model`
- `dt`
- optional `stepper`
- metadata

`RuntimeStepResult` contains:

- `state`
- `diagnostics`
- `events`

`RuntimeRunResult` contains:

- final `state`
- per-step `RuntimeStepResult` records
- flattened runtime events

`RuntimeEvent` contains:

- `name`
- optional `step`
- JSON-friendly payload

## Current Validation

The runtime tests cover two levels:

- a fake step function validates event emission and diagnostics preservation
- a fake loop validates multi-step aggregation, zero-step runs, and negative
  step rejection
- a fake RK4 step function validates the intended runtime-to-timestep call
  shape:

```text
run_one_step
  -> injected step_function
  -> step_kinetic_field_rk
  -> RuntimeStepResult
```

The RK validation uses a fake stage evaluator. It does not load cases, build
meshes, solve fields, or import physics internals from the runtime layer.

## Dependency Direction

Allowed direct dependencies:

- `runtime`
- `model`
- `state`
- `timestep`

Forbidden direct dependencies:

- `kinetic`
- `field_solver`
- `math_ops`
- `mesh`
- `io`
- `backend`
- `cli`

The runtime can invoke injected timestep functions, but it must not import
physics or field-solver internals directly.
