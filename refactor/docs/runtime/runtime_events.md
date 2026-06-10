# Runtime Events

The runtime communicates through structured events. Observers should not need
private access to runtime internals.

## Core Events

- `setup_started`
- `layout_resolved`
- `setup_finished`
- `compile_started`
- `compile_finished`
- `run_started`
- `step_started`
- `step_finished`
- `run_finished`

The current skeleton emits:

- `run_started`
- `step_started`
- `step_finished`
- `run_finished`

`run_one_step` and `run_steps` return their emitted events and can also dispatch
the same events to observers. Returned events remain the source of truth for
tests and callers that do not install observers.

## Event Payload Rules

- Payloads must be JSON-serializable after applying the runtime JSON helper.
- Events should include `step` when they refer to a production step.
- The resolved runtime layout must be emitted before compilation starts.
- Timings are observer responsibilities unless the runtime phase itself owns the
  measurement.
- Memory data is never collected by the core runtime.

`runtime_event_to_jsonable` converts event records and nested payload values to
plain JSON-compatible containers. Opaque objects are represented with `repr`.

Runtime reports can derive event counts from returned events, but observers are
the preferred way to collect summaries during longer runs.
