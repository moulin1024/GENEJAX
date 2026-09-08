# Runtime Report Serialization

`io.reports` owns the boundary that converts runtime reports into JSON-friendly
data.

## Contract

`serialize_runtime_report(report)` accepts a `RuntimeReport` and returns a
dictionary suitable for standard JSON encoding.

`ReportWriter` is a protocol for future sinks that accept serialized report
payloads. The current skeleton does not write files.

## Boundary

Runtime reports are already compact pure-data records. The IO layer is
responsible only for serialization shape and future external sinks.

`io.reports` may import runtime report records. It must not import kinetic,
field-solver, math-ops, mesh, timestep, backend, or CLI modules.
