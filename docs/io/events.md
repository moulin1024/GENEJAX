# Runtime Event Serialization

`io.events` owns the boundary that converts runtime event records into
JSON-friendly data.

## Contract

`serialize_runtime_events(events)` accepts an iterable of `RuntimeEvent`
records and returns a tuple of dictionaries. The conversion uses the runtime
event JSON helper, so nested payloads are reduced to plain containers and
opaque objects are represented with strings.

`EventWriter` is a protocol for future sinks that accept serialized event
records. The current skeleton does not open files or choose output paths.

## Boundary

`io.events` may import runtime event records. It must not import kinetic,
field-solver, math-ops, mesh, timestep, backend, or CLI modules.
