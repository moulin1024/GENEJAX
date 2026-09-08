# Local Data-Movement Harness

The local data-movement harness is the first backend path that transforms real
payloads. It is still not a distributed backend: it uses in-memory `numpy`
arrays and rank-indexed records.

## Current Support

- gather rank-local arrays along `phi`
- broadcast one global array record to all ranks
- clipped halo exchange along `phi`
- reductions over one gathered global axis with `sum`, `max`, or `min`

`LocalCommunicationAdapter` uses `LocalCommunicationHarness` helpers to convert:

```text
rank-local LoweredArray records
  -> global LoweredArray
  -> rank-indexed global LoweredArray records
  -> rank-indexed halo-visible LoweredArray records
  -> reduced global LoweredArray records
```

Halo exchange v1 supports `boundary="none"` and `boundary="clamped"`. It clips
halo ranges to the global array bounds and does not implement periodic wrap.

Reduction v1 reuses gather validation, reconstructs the global payload, and
then applies `sum`, `max`, or `min` over the declared axis. The result removes
that axis from `axis_names` and returns `storage="global"`.

## Validation

The harness checks:

- complete rank coverage
- rank key matches `layout.process_index`
- shared `process_count`
- shared axis names and global shape
- local payload shape matches local shape metadata

Missing ranks, mismatched axes, or inconsistent layouts fail before payload
movement.

## Non-Responsibilities

This adapter does not:

- import JAX
- run collectives
- integrate into production runtime

It exists to prove that adapter results can represent real payload
transformations before a JAX communication prototype is introduced.

`backend.local_execution` connects this adapter to `PreparedExecution` records
so rank-local lowered states can be gathered and broadcast without changing the
runtime execution API.
