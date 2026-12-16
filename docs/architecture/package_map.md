# Package Map

The source tree is organized into clean responsibility layers with HYPRE
(CUDA + CPU fallback via XLA FFI) as the production field solver, native JAX
Pallas-Triton GPU kinetic kernels, and a sparse direct solver as a small-mesh
verification oracle.

```text
genejax/
  case/         input intent and path resolution
  equilibrium/  2D numerical equilibrium splines and domain predicates
  mesh/         single-layer FCI mesh generation and NetCDF schema
  numerics/     velocity grids, B-splines, and explicit RK schemes
  model/        backend-neutral physics records and execution policies
  math_ops/     pure mathematical array operators
  kinetic/      kinetic physics terms, Vlasov, and BGK operators
  state/        dynamic global-state contract
  field_solver/ field-equation contracts, single-layer assembly, direct oracle, validation
  operators/    backend-neutral physics operators (GyrokineticRhsOperator)
  timestep/     time integration (RK4, FERK4, FE-LSRK54) and stage boundaries
  sharding/     axes, shard ranges, RZ partitioning, layouts, collectives
  backend/      lowering protocols and JAX / Pallas-Triton / HYPRE FFI backend
  runtime/      planning, prepared runs, execution lifecycle, event stream
  observers/    event consumers for timing, profiling, and memory
  io/           external file formats and serialized runtime outputs
  workflows/    high-level run_case and initialization orchestration
  cli/          argument parsing only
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

This import graph is enforced automatically by `tests/test_architecture_layers.py`.
