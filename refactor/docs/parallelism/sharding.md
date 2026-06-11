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

The current production distributed axes are `phi`, `v_parallel`, `mu`, and
`species`.  The `mesh` axis remains part of the state contract, but mesh/R-Z
domain decomposition is deferred to a field-solver/domain-decomposition track.

## ShardingSpec

`ShardingSpec` describes requested global partitioning:

- `phi`
- `species`
- `v_parallel`
- `mu`
- `mesh` (planned for field-solver/domain decomposition, not a current
  production direct-run axis)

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

## Current Code Contract

The current skeleton names the backend-neutral record `ShardingLayout`.

Core records:

- `AxisShardingSpec`: requested partitioning for one logical axis
- `ShardingSpec`: requested global sharding plan
- `ProcessInfo`: backend-neutral process identity
- `AxisPartition`: one logical axis, its global size, owned local range, and
  halo width
- `ShardingLayout`: local process identity plus resolved axis partitions
- `ShardedArraySpec`: logical array name, axis names, global shape, and local
  shape
- `LocalArrayView`: semantic wrapper that states whether a payload represents
  local, global, or backend-distributed storage
- communication requirement records for halo, reduction, and gather needs

Top-level records carry the layout explicitly:

- `StaticModel.sharding_spec`
- `StaticModel.sharding_layout`
- `RuntimePlan.sharding_spec`
- `RuntimePlan.process_info`
- `DynamicState.sharding_layout`
- `RuntimePlan.sharding_layout`
- `RuntimePlan.shard_context`

Single-process execution is represented by `single_process_layout(...)`, where
local owned shapes equal global shapes. This keeps the API layout-aware before
multi-process execution exists.

`resolve_sharding_layout(...)` is the preferred boundary for converting
requests into layouts. The first resolver supports one partitioned axis and
full local visibility for all other axes.

`prepare_runtime_plan(...)` is the orchestration boundary that applies the
resolver to one runtime plan. It fails fast if plan/static specs disagree, if
plan/static layouts disagree, or if an explicit layout conflicts with the
layout resolved from the spec.

`RuntimeShardContext` binds a resolved layout to communication requirements.
It is the record passed from runtime into stage construction when a stage needs
to know both its local shard and the communication it must request.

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
