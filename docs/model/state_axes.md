# State Axes

State records distinguish logical axes from physical storage.

## Initial Global Axes

```text
distribution: phi, species, mesh, v_parallel, mu
fields:       phi, mesh
```

`StateAxes.storage` names the storage interpretation. The current skeleton uses
`"local"` by default. In a single-process layout, local and global shapes are
identical; in future multi-process layouts, `DynamicState.sharding_layout`
describes how local storage maps back to global logical axes.

## Required Decisions

- Which axes are semantically global for all operators?
- Which axis metadata travels with every state object?
- How are local shard arrays named differently from global arrays?
- How are backend-distributed arrays represented in documentation?

## Placeholder Contract

All future state contracts must explicitly say whether an API accepts:

- global logical arrays
- local physical shard arrays
- backend-distributed arrays

`DynamicState` carries optional `sharding_layout` metadata. Sharding-aware
paths should now prefer `LocalArrayView` payloads so the state can say whether
the distribution and fields are local, global, or backend-distributed.

The fake allocation skeleton in `state.allocation` derives these views from a
resolved `ShardingLayout`. It is a contract test tool, not a physical
initializer.
