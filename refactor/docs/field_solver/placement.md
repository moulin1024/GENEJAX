# Field Solver Placement

Field solver placement describes where the field solve is assigned. It is not a
domain decomposition contract.

## Contract

`FieldSolverPlacement` contains:

- `mode`: `local` or `delegated`
- `device_role`: `default` or `field_solver`
- `replicated_inputs`
- `returns_global_fields`

The default is a local single-device solve:

```text
FieldSolverPlacement(
  mode="local",
  device_role="default",
  replicated_inputs=True,
  returns_global_fields=True,
)
```

`mode="delegated"` describes a future path where a stage assigns the field
solve to a dedicated device role or service. The current skeleton records this
decision but does not move data or call backend APIs.

`field_solver_communication_plan(...)` converts placement plus a resolved
`ShardingLayout` into backend-neutral gather requirements. It does not execute
the gather. For the current single-GPU field solver plan, partitioned field
axes must be gathered to the solver process and global field outputs must be
made visible to every shard.

`validate_field_solver_stage_boundary(...)` checks that a stage communication
plan contains those gather requirements when the placement expects global or
replicated inputs.

## Runtime Shape

The placement can be stored on `StaticModel.field_solver_placement`, passed
through `KineticFieldStageInputs.field_solver_placement`, and recorded in
`FieldSolveDiagnostics.placement`.

## Boundary

The first refactor target keeps the field solver as a single-GPU task. Kinetic
state may become sharded, but field solve inputs are expected to be replicated
or gathered before the delegated solve boundary.

If field solves later become multi-GPU, that work should add explicit
communication requirements. The placement contract should remain the statement
of where the solve runs.
