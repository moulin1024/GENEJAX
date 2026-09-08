# Stage Boundary Validation

`timestep.stage.validation` validates data ownership at the kinetic-field stage
boundary.

## Checks

`validate_kinetic_field_stage_inputs(...)` checks:

- distribution array views use the expected distribution axes
- field array views use the expected field axes
- array views agree with the stage `ShardingLayout`
- `RuntimeShardContext` and explicit stage layout do not conflict
- field-solver placement has the gather requirements it needs

The validator does not execute kinetic terms, solve fields, or move data. It
only fails fast when stage inputs do not match the ownership contract.

## Field Solver Boundary

The current field solver remains a single-GPU task. If the kinetic state is
sharded and the field solver expects global inputs, the stage communication
plan must contain the gather requirements declared by
`field_solver_communication_plan(...)`.

This makes gather/scatter requirements visible before backend collectives are
implemented.
