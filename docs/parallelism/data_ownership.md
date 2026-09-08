# Data Ownership

Parallel execution is represented as a chain of explicit ownership contracts:

```text
ShardingSpec
  -> RuntimePlan
  -> ShardingLayout
  -> RuntimeShardContext
  -> LocalArrayView
  -> DynamicState
  -> KineticFieldStageInputs
  -> stage boundary validation
  -> backend lowering
  -> fake executable stage
```

## Rules

- `ShardingSpec` declares intent.
- `ShardingLayout` describes one process-local view of global axes.
- `RuntimeShardContext` adds communication requirements to a layout.
- `LocalArrayView` states whether a payload is local, global, or backend-owned.
- `DynamicState` stores views without executing communication.
- Stage validation checks ownership before orchestration touches physics terms.
- Backend lowering converts validated ownership into action records and fake
  executable boundaries.

## Current Field Solver Rule

The field solver is assigned as a single-GPU task for now. It can be local or
delegated, but it does not own domain decomposition. If field inputs are needed
from sharded state, the communication plan must explicitly request gather.

This keeps field-solver placement separate from sharding and prevents hidden
local/global array assumptions.
