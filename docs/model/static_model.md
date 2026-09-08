# Static Model

`StaticModel` owns immutable inputs reused across timestep stages.

It does not construct those inputs. It only names stable ownership slots so
runtime and stage-input builders do not pass loose dictionaries through the
entire stack.

## Slots

Current skeleton slots:

- `case`
- `mesh`
- `geometry`
- `velocity_grid`
- `species`
- `sharding_spec`
- `sharding_layout`
- `kinetic_static_arrays`
- `ohm_arrays`
- `field_inputs_static`
- `field_static`
- `field_caches`
- `field_solver_placement`
- `plans`
- `policies`
- `metadata`

These slots are intentionally opaque. The owning package defines each concrete
record. For example, field-solver caches remain field-solver records even when
they are stored in `StaticModel`.

`sharding_layout` is the exception to the opaque-slot rule: it is a
backend-neutral top-level contract shared by model, state, and runtime records.
It still does not contain backend device objects.

`field_solver_placement` records where the field solver should run. It is a
field-solver contract and does not imply runtime communication.

## Non-Responsibilities

`StaticModel` must not:

- parse parameter files
- generate mesh artifacts
- assemble field equations
- build kinetic RHS terms
- run solvers
- choose backend lowering
- emit runtime events

## Stage Context

`StageContext` binds:

- one `StaticModel`
- one `DynamicState`
- one stage time
- one stage index
- optional stage args
- optional resolved sharding layout
- optional shard context

`timestep.stage_inputs.build_kinetic_field_stage_inputs` consumes
`StageContext` and produces `KineticFieldStageInputs`. This keeps `model`
independent from timestep output types while keeping `timestep.rk` independent
from large static-array construction details.

When `StaticModel`, `DynamicState`, or `StageContext` provide sharding layouts,
`StageContext` validates that they are consistent and exposes the resolved
layout to stage input builders.

## Dependency Rules

`model` may import:

- `case`
- `state`
- `sharding`
- other `model` modules

`model` must not import:

- `kinetic`
- `field_solver`
- `timestep`
- `runtime`
- `backend`
- `cli`

## Sharding Ownership

`StaticModel` may carry `sharding_spec` when the case or configuration declares
how global axes should be partitioned. It may also carry `sharding_layout` after
runtime preparation.

The ownership split is:

- `sharding_spec`: requested global partitioning
- `process_info`: runtime/process identity, owned by `RuntimePlan`
- `sharding_layout`: resolved local view for one process
- `shard_context`: runtime binding of layout and communication requirements

Model code does not resolve specs. `prepare_runtime_plan(...)` owns that
transition and updates both `RuntimePlan` and `StaticModel` with the concrete
layout.
