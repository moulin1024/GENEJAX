# Runtime Events

The runtime communicates through structured events. Observers should not need
private access to runtime internals.

## Core Events

- `setup_started`
- `layout_resolved`
- `setup_finished`
- `compile_started`
- `compile_finished`
- `step_started`
- `step_finished`
- `run_finished`

## Event Payload Rules

- Payloads must be JSON-serializable after applying the runtime JSON helper.
- Events should include `step` when they refer to a production step.
- The resolved runtime layout must be emitted before compilation starts.
- Timings are observer responsibilities unless the runtime phase itself owns the
  measurement.
- Memory data is never collected by the core runtime.
