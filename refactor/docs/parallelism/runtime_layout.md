# Runtime Layout

`RuntimeLayout` is the resolved execution plan. It is derived from requested
sharding and runtime process information before state allocation.

## Responsibilities

- name global axes
- record partition counts
- identify the local process or shard
- describe local shard ranges
- expose layout metadata to observers and output writers

## Open Design Points

- exact representation of shard ranges
- whether halos are part of layout or a separate communication plan
- how multi-process and single-process layouts share one contract
- how backend device meshes are derived from backend-neutral layout
