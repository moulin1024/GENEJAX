# State Allocation

`state.allocation` is a fake allocation skeleton used to fix sharded state
contracts before real case loading and backend allocation are connected.

## Current Contract

`allocate_dynamic_state(layout, spec=...)` creates:

- a distribution `LocalArrayView`
- field `LocalArrayView` records
- shape-only fake array payloads
- a `DynamicState` carrying the same `ShardingLayout`

The allocator derives shapes from `ShardingLayout`:

- local distribution storage uses `layout.local_shape(distribution_axes)`
- global field storage uses `layout.global_shape(field_axes)`

## Non-Responsibilities

The allocation skeleton does not:

- read cases
- build meshes
- initialize physical profiles
- allocate JAX arrays
- execute communication

Its purpose is to make state ownership testable for rank-local and replicated
payloads before numerical initialization is migrated.
