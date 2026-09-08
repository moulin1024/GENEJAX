# Observers

Observers consume runtime events.

## Contract

Runtime observers implement two methods:

- `emit(event)` consumes one `RuntimeEvent`
- `close()` releases observer-owned resources

The runtime dispatches events in the same order returned by `run_one_step` and
`run_steps`. Observer failures are fail-fast: exceptions propagate to the
caller, and the runtime does not hide partially observed runs.

`ObserverSet` is the ordered collection used by the runtime. It normalizes
observer tuples and provides explicit `emit`, `emit_many`, and `close` methods.

## Core In-Memory Observers

The runtime package provides two small observers for tests and lightweight
callers:

- `EventRecorder` stores the full event stream in memory.
- `EventCounter` stores only counts, total event count, latest step, and latest
  event time.

Both observers are non-IO utilities. Their `close()` methods mark them closed
without discarding recorded events or summaries.

`EventCounter.summary()` returns the compact `EventSummary` used by runtime
report building.

## Planned Observers

- output observer
- profile observer
- memory observer
- validation observer

## Boundary

Observers can eventually write files and reports at the application edge. They
cannot implement physics operators, compile backend code, or control the
runtime loop.

## Shared Runtime Requirement

Production output, profiling, and memory profiling must observe the same event
stream from the same runtime path.
