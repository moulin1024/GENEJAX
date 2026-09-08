# Runtime Reports

Runtime reports are the pure-data boundary for finished runs.

## Contract

`RuntimeReport` contains a compact summary:

- final step
- final time
- number of completed steps
- total event count
- event counts by name
- sharding metadata summary when available
- optional metadata

`StageCommunicationReport` is the per-stage communication audit record used by
the sharded RK proof path. It contains:

- required communication actions declared by the stage input plan
- executed backend adapter actions
- output storage/shape metadata for each executed action
- applied stage-facing communication visibility

`build_runtime_report` accepts a `RuntimeRunResult` and an optional
`EventSummary`. If no event summary is provided, the report builder derives one
from the returned runtime events.

## Boundary

Runtime reports do not contain dynamic arrays, field arrays, distribution
arrays, mesh artifacts, profile samples, memory samples, backend device
objects, or file paths.

Stage communication reports follow the same boundary. They record shapes,
storage tags, action kinds, axes, payload metadata, and counts. They do not store
array payloads or backend device objects.

The report object is intended to be JSON-friendly after standard dataclass
conversion. Writing JSON, choosing filenames, and formatting user-facing output
belong outside the core runtime package.

## Use With Observers

`EventCounter` is the preferred input when a caller already installs observers:

```text
run_steps(..., observers=(counter,))
  -> RuntimeRunResult
counter.summary()
  -> EventSummary
build_runtime_report(run_result, event_summary=summary)
  -> RuntimeReport
```

The report builder depends on data records, not on observer objects.
