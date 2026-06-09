# Sharding

Sharding is a first-class design input. The standalone runtime should never be
designed as a serial implementation with parallelism added afterward.

## Principles

- Global array axes are part of the public state contract.
- Runtime construction receives a `ShardingSpec` before arrays are allocated.
- Initial state creation, solver setup, stepping, output, and profiling all see
  the same layout description.
- Single-process execution is represented as a valid sharding plan with one
  partition, not as a separate code path.

## Global Axes

The first state contract uses these axes:

```text
distribution: phi, species, mesh, v_parallel, mu
fields:       phi, mesh
```

The initial supported partition axis is `phi`. Other axes remain globally
visible in the contract so future partitioning does not require changing state
names.

## ShardingSpec

`ShardingSpec` describes requested global partitioning:

- `phi`
- `mesh`
- `species`
- `v_parallel`
- `mu`

The first vertical slice may require every value except `phi` to be `1`, but
those dimensions still belong in the specification from day one.

## RuntimeLayout

`RuntimeLayout` is the resolved plan used by the runtime:

- global axis names
- partition counts
- process count
- local shard identity

Backend-specific device meshes can be derived from this layout, but they should
not replace it as the public contract.

## No Algorithm Duplication

Sharding must not create separate physics algorithms. It should describe how
global axes are partitioned and what communication is required.

For example, the physics layer may define one static RHS operator. The sharding
and backend layers decide whether that operator runs on one shard, phi shards,
velocity windows, or future multi-axis partitions.

If adding a sharding mode requires copying a whole operator implementation, the
boundary is wrong. The missing abstraction is likely one of:

- shard-local views of global state
- halo exchange requirements
- named reductions over partitioned axes
- backend lowering for a specific layout
