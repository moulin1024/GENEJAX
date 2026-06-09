# Package Map

The source tree started as a design skeleton. Mesh generation and the first GMG
field-solver slice are now implemented, while runtime integration remains
future work.

This map should eventually become the documentation site's package guide.

```text
genejax_refactor/
  case/        input intent and path resolution
  model/       backend-neutral physics and numerics records
  math_ops/    pure mathematical array operators
  kinetic/     kinetic physics terms and RHS composition
  state/       dynamic global-state contract
  mesh/        mesh generation contracts and artifact schema
  field_solver/ matrix-free field-equation solves
  operators/   backend-neutral physics operators
  timestep/    time integration composition
  sharding/    axes, shard ranges, layouts, collectives
  backend/     lowering to executable implementations
  runtime/     planning, execution lifecycle, event stream
  observers/   event consumers for output, profile, memory
  io/          external file formats
  cli/         argument parsing only
```

## Dependency Direction

Allowed high-level direction:

```text
cli -> runtime -> backend -> operators/model/state/sharding
cli -> mesh request construction
cli -> field_solver validation/audit entry points
observers -> events/runtime reports
io -> model/case records
mesh -> case/model/io records
field_solver -> numerics/hierarchy records
kinetic -> math_ops
field_solver -> math_ops
```

Forbidden direction:

```text
model -> backend
operators -> runtime
operators -> cli
operators -> observers
sharding -> operators physics algorithms
math_ops -> kinetic/field_solver/runtime/backend/sharding
kinetic -> field_solver/runtime/backend/cli/timestep
mesh -> runtime stepping
mesh -> field solver execution
field_solver -> runtime workflow
field_solver -> physics operator construction
backend -> cli
runtime -> cli
```

The exact import graph should become an architecture test before implementation
starts.
