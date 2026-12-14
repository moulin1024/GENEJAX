# Package Map

The source tree is organized into clean responsibility layers with HYPRE
(CUDA + CPU fallback via XLA FFI) as the production field solver and a small
SciPy/JAX banded direct solver as a verification oracle.

This map should eventually become the documentation site's package guide.

```text
genejax/
  case/        input intent and path resolution
  model/       backend-neutral physics and numerics records
  math_ops/    pure mathematical array operators
  kinetic/     kinetic physics terms and RHS composition
  state/       dynamic global-state contract
  mesh/        mesh generation contracts and artifact schema
  field_solver/ field-equation contracts, direct oracle, and validation
  operators/   backend-neutral physics operators
  timestep/    time integration composition
  sharding/    axes, shard ranges, layouts, collectives
  backend/     lowering to executable implementations
  runtime/     planning, execution lifecycle, event stream
  observers/   event consumers for output, profile, memory
  io/          external file formats and serialized runtime outputs
  cli/         argument parsing only
```

## Dependency Direction

Allowed high-level direction:

```text
cli -> runtime -> backend -> operators/model/state/sharding
cli -> mesh request construction
cli -> field_solver validation/audit entry points
observers -> events/runtime reports
io -> runtime reports/events
io -> model/case records
mesh -> case/model/io records
model -> case/state records
field_solver -> numerics/hierarchy records
field_solver -> placement records
kinetic -> math_ops
field_solver -> math_ops
model/state/runtime -> sharding records
```

Forbidden direction:

```text
model -> backend
model -> kinetic/field_solver/timestep/runtime/cli
state -> kinetic/field_solver/timestep/runtime/backend/cli
case -> kinetic/field_solver/timestep/runtime/backend/cli
operators -> runtime
operators -> cli
operators -> observers
sharding -> operators physics algorithms
sharding -> runtime/backend/io/cli
math_ops -> kinetic/field_solver/runtime/backend/sharding
kinetic -> field_solver/runtime/backend/cli/timestep
mesh -> runtime stepping
mesh -> field solver execution
field_solver -> runtime workflow
field_solver -> physics operator construction
backend -> cli
runtime -> cli
runtime -> io
```

The exact import graph should become an architecture test before implementation
starts.
