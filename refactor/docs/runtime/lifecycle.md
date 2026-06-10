# Runtime Lifecycle

The runtime owns execution lifecycle. It should expose lifecycle progress
through events rather than through separate run/profile/memory control flows.

## Planned Lifecycle

```text
resolve case
resolve sharding layout
build static model
allocate initial state
lower operators
compile executable pieces
step runtime
emit final report
```

## Current Skeleton

The current runtime implementation covers an injected single step and a
multi-step loop around it:

```text
RuntimePlan + DynamicState
  -> run_one_step(step_function=...)
  -> RuntimeStepResult(events=(step_started, step_finished))

RuntimePlan + DynamicState
  -> run_steps(num_steps, step_function=...)
  -> RuntimeRunResult(events=(run_started, ..., run_finished))
```

Case loading, static-model construction, backend lowering, and observers remain
outside this skeleton.

`prepare_runtime_plan(...)` now covers the sharding preparation step without
owning case loading or backend setup. It takes a `RuntimePlan`, global
`axis_sizes`, and optional `ProcessInfo`, then returns a plan whose static model,
layout, and shard context are internally consistent.

The runtime loop still receives an already prepared plan. This keeps execution
simple and makes sharding resolution a visible lifecycle phase rather than an
implicit side effect inside `run_one_step`.

The next state boundary is fake allocation:

```text
prepared RuntimePlan.sharding_layout
  -> allocate_dynamic_state
  -> DynamicState(LocalArrayView payloads)
  -> build stage inputs
  -> validate stage boundary
```

This remains outside real case loading and backend allocation.

`prepare_execution(...)` extends this into the first backend handoff:

```text
validated stage inputs
  -> lowered runtime plan
  -> lowered dynamic state
  -> lowered communication actions
  -> fake executable stage
```

The handoff is explicit. `runtime.step` and `runtime.loop` still do not import
backend modules.

## Design Rule

Observers may record lifecycle events, but they must not drive lifecycle
transitions.
