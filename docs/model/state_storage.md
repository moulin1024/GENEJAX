# State Storage

State payloads must state whether they represent local shard data, replicated
global data, or a future backend-distributed array.

## Storage Modes

`LocalArrayView.storage` uses three values:

- `local`: payload shape matches the owned local shard
- `global`: payload shape matches the full global logical array
- `backend`: payload is owned by a backend sharding object and is not shape
  checked by this layer

`DynamicState.distribution` and `FieldState` remain permissive while migration
is incremental, but sharding-aware paths should carry `LocalArrayView` payloads.

## Ownership Rule

State records may carry payload views and a resolved `ShardingLayout`. They do
not decide how to gather, scatter, communicate halos, or lower arrays to JAX.
Those actions belong to runtime/backend lowering phases.

The state layer may validate local/global shape metadata because it imports only
backend-neutral sharding contracts.
