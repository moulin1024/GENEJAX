# Sharded Array Views

Sharded array views describe the storage semantics of array payloads without
wrapping backend arrays or executing communication.

## Contract

`LocalArrayView` contains:

- logical array name
- raw array payload
- `ShardedArraySpec`
- `ShardingLayout`
- storage mode: `local`, `global`, or `backend`

The view is a semantic contract. It does not slice arrays, move data, allocate
halo cells, or call backend APIs.

## Shape Checking

`make_local_array_view` derives a `ShardedArraySpec` from a layout and axis
names.

If the payload exposes `.shape`, the view checks:

- `storage="local"` against the spec local shape
- `storage="global"` against the spec global shape
- `storage="backend"` skips shape checking

Opaque payloads without `.shape` are accepted. This keeps the contract usable
before every array-producing path has been migrated.

## Migration Rule

Existing kinetic and field-solver inputs may continue to carry raw arrays while
the refactor is still incremental. New sharding-aware boundaries should prefer
array views when they need to state whether a payload is local, global, or
backend-distributed.

`state.allocation.allocate_dynamic_state` is the first producer of these views.
`timestep.stage.validation.validate_kinetic_field_stage_inputs` is the first
consumer that treats the view metadata as a boundary contract.
