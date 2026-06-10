# Runtime Layout

`RuntimeLayout` is the resolved execution plan. It is derived from requested
sharding and runtime process information before state allocation.

The current code names this resolved plan `ShardingLayout`. It is produced by
`resolve_sharding_layout(ShardingSpec, axis_sizes, ProcessInfo)`.

## Responsibilities

- name global axes
- record partition counts
- identify the local process or shard
- describe local shard ranges
- expose layout metadata to observers and output writers

## Current Skeleton

`ShardingLayout` is intentionally backend-neutral. It contains process metadata
and `AxisPartition` records, but no JAX devices, MPI communicators, or backend
mesh objects.

The layout can derive:

- global shape for a tuple of axis names
- owned local shape for a tuple of axis names
- JSON-friendly summary metadata for runtime reports
- array specs for semantic array views

Halo width is stored on each `AxisPartition`. The current skeleton records halo
extent but does not execute halo exchange.

`StageContext` is the first orchestration record that resolves static/state
layout metadata for one numerical stage. `KineticFieldStageInputs` then carries
the resolved layout to stage orchestration without changing array payloads.

`prepare_runtime_plan(...)` is the runtime boundary that resolves intent into
the concrete local layout:

```text
RuntimePlan.sharding_spec
  + StaticModel.sharding_spec
  + ProcessInfo
  + axis_sizes
  -> RuntimePlan.sharding_layout
  -> RuntimePlan.shard_context
```

`ShardingSpec` remains a declaration. Numerical stages do not inspect it.
Stages only receive `ShardingLayout` and, where communication requirements are
needed, `RuntimeShardContext`.

`LocalArrayView` is the next contract for boundaries that need to make payload
storage explicit. It can validate local/global shapes without depending on JAX
or another backend.

## Open Design Points

- exact representation of shard ranges
- whether halos are part of layout or a separate communication plan
- how multi-process and single-process layouts share one contract
- how backend device meshes are derived from backend-neutral layout
