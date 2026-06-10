# Backend Executable

`ExecutableStage` is the fake executable boundary for the refactor.

## Contract

It records:

- stage name
- lowered runtime plan
- lowered dynamic state
- lowered communication actions
- communication schedule
- optional communication trace
- whether stage inputs were validated before construction

`build_executable_stage(...)` refuses to build unless `validated=True`.

## Communication

Milestone 1 allows pending communication by default. That means the executable
can carry gather, halo, and reduction actions even when the selected backend
does not yet support them.

When `allow_pending_communication=False`, builder capability checks fail fast if
the backend does not support an action kind.

When `execute_fake_communication=True`, the executable builder runs the fake
communication executor and attaches a `CommunicationTrace`. The trace records
what would have executed or been skipped, but still does not move data.

## Non-Responsibilities

The fake executable does not:

- run numerical kernels
- move data
- exchange halos
- compile JAX programs
- allocate devices

It exists to fix the handoff from validated runtime contracts to a future real
backend.
