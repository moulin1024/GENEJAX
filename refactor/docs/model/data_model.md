# Data Model

The data model is deliberately small. Each object carries one ownership
responsibility and avoids hidden access to global configuration.

## CaseSpec

`case.CaseSpec` identifies input files and run intent:

- `params_path`
- `mesh_path`
- `equilibrium_path`
- optional `restart_path`
- optional `output_dir`
- optional requested sharding
- metadata

Path resolution belongs here, not in CLI code. `CaseSpec` does not parse
physics models, load arrays, or choose a backend.

## StaticModel

`model.StaticModel` is immutable runtime input:

- case intent
- mesh and geometry slots
- velocity-grid and species slots
- static arrays used by kinetic terms
- Ohm input arrays
- opaque field-solver static/caches slots
- plans and policies
- metadata

The fields are intentionally opaque at this layer. Concrete packages own the
records they store in these slots. `model` names the ownership slots but does
not run field solves, build kinetic terms, or import backend code.

## DynamicState

`state.DynamicState` contains dynamic arrays and scalar time metadata:

- `time`
- `step`
- `distribution`
- `fields`
- `axes`

`state.FieldState` contains:

- `phi`
- `apar`
- `bpar`
- `epar`

`state.StateAxes` records the logical axes:

```text
distribution: phi, species, mesh, v_parallel, mu
fields:       phi, mesh
```

State records do not know how RHS terms, field solves, or RK stages are
computed.

## StageContext

`model.StageContext` binds one static model to one dynamic state and RK stage:

- `static_model`
- `state`
- `stage_time`
- `stage_index`
- optional `args`

It is a context record, not a solver. Future stage-input builders may consume
`StageContext` to build `KineticFieldStageInputs`.

## ShardingSpec

`ShardingSpec` is backend-neutral and belongs near the top of the data model:

- `phi`
- `mesh`
- `species`
- `v_parallel`
- `mu`

Every axis in the global state layout has an explicit partition count. Single
process execution uses all ones.

## RuntimeLayout

`RuntimeLayout` is the resolved execution plan. It records the requested
`ShardingSpec`, process count, process index, and named axes. Runtime events,
observers, and output writers should consume this layout rather than inventing
their own sharding metadata.

Local physical storage may be sharded, but APIs should make it explicit whether
they accept global arrays, local shard arrays, or backend-distributed arrays.
The current skeleton represents this through `ShardingLayout` on
`StaticModel`, `DynamicState`, and `RuntimePlan`.

## Ownership Flow

The intended construction flow is:

```text
CaseSpec
  -> StaticModel
  -> DynamicState
  -> StageContext
  -> timestep.stage input builder
```

The import direction does not need to mirror every construction arrow. The
important rule is that state/model records remain backend-neutral and do not
import kinetic, field-solver, timestep, runtime, backend, or CLI layers.
