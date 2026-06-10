# Runtime Execution Handoff

`runtime.execution.prepare_execution(...)` is the first end-to-end handoff from
runtime contracts to backend lowering.

## Sequence

```text
RuntimePlan + axis_sizes
  -> prepare_runtime_plan
  -> allocate_dynamic_state or use provided state
  -> StageContext
  -> build_kinetic_field_stage_inputs
  -> validate_kinetic_field_stage_inputs
  -> lower_runtime_plan
  -> lower_dynamic_state
  -> lower_communication_plan
  -> build_executable_stage
```

The returned `PreparedExecution` contains:

- prepared runtime plan
- dynamic state
- stage inputs
- fake executable stage

## Boundary

`runtime.execution` is allowed to import backend and timestep orchestration
contracts. `runtime.step` and `runtime.loop` remain backend-free.

This keeps regular lifecycle loops simple while still making the executable
handoff explicit and testable.

`prepare_execution(..., execute_fake_communication=True)` asks the fake backend
to attach a communication trace to the executable. This is still not real
communication; it records scheduled actions as executed or skipped according to
backend capabilities.

`backend.local_execution` can consume multiple `PreparedExecution` records and
run local in-memory gather/broadcast data movement over their lowered state.
This keeps payload transformation in the backend package rather than in
`runtime.execution`.
