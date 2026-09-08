# Local Execution Data Movement

Local execution data movement connects prepared fake executions to the local
in-memory communication adapter.

## Contract

`gather_prepared_distribution(...)` consumes rank-indexed prepared executions
and gathers their lowered distribution arrays into one global `LoweredArray`.

`broadcast_to_prepared_ranks(...)` consumes one global `LoweredArray` and
replicates it to the layouts carried by prepared executions.

`run_local_data_movement(...)` combines gather and optional broadcast for the
field-solver-style proof path.

`execute_local_communication_actions(...)` consumes prepared executions that
share the same lowered communication action sequence. It executes each action
against the lowered distribution arrays using `LocalCommunicationAdapter` and
returns ordered `CommunicationAdapterResult` records. The current local runner
supports:

- clipped halo exchange
- `sum`, `max`, and `min` reductions
- gather into a global lowered array

`apply_local_communication_actions(...)` executes the same sequence and converts
the results into `AppliedCommunicationContext` for runtime/stage handoff.

## Boundary

This layer does not modify runtime execution, run physics, or call JAX. It is a
backend proof path for the already prepared execution records.

Missing ranks, missing gather actions, inconsistent action sequences, and
inconsistent local data movement metadata fail before payload movement.
