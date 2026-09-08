# Backend Communication

Backend communication has two layers:

- scheduler/executor records for trace-only fake execution
- payload-transforming adapters for local and JAX data movement

## Scheduler

`schedule_communication_actions(...)` converts lowered communication actions
into a `CommunicationSchedule`.

The scheduler:

- preserves action order
- assigns stable step indices
- returns an empty schedule for single-process layouts

It does not perform dependency analysis beyond this first ordering contract.

## Fake Executor

`FakeCommunicationExecutor` consumes a `CommunicationSchedule` and returns a
`CommunicationTrace`.

The executor uses a `FakeCommunicationAdapter`, so capability checks share the
same adapter contract that real backends will implement.

Each step becomes:

- `executed` when backend capabilities support the action
- `skipped` with reason `unsupported` when pending communication is allowed
- an error when unsupported actions are disallowed

No arrays are gathered, reduced, exchanged, scattered, or broadcast.

## Payload Adapters

`LocalCommunicationAdapter` performs the same lowered actions with in-memory
`numpy` arrays. It is the ordering and shape oracle for small tests.

`JaxCommunicationAdapter` performs the same lowered actions with `jax.numpy`
arrays. Version 1 supports:

- gather along a declared axis, currently exercised for `phi`
- broadcast/replicate global arrays to rank-indexed backend arrays
- `sum`, `max`, and `min` reductions over a declared axis
- clipped halo exchange for `none` and `clamped` boundaries

Periodic halo exchange, device placement, JIT, and real cross-device
collectives remain intentionally unsupported.

`execute_local_communication_actions(...)` and
`execute_jax_communication_actions(...)` are the prepared-execution bridges.
Both collect rank distributions, require shared action sequences, and return
the same `results` plus `required_actions` contract so runtime code can swap
the runner without changing physics inputs.

## Purpose

This layer fixes communication traces and payload transformation before real
collective adapters exist. Backend adapters should be replaceable without
changing runtime, model, state, or physics contracts.
